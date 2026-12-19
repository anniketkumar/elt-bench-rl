"""Credential-free end-to-end test of the environment.

A scripted agent drives the real environment through the same message-level
interface the policy uses (assistant messages with tool calls in, tool
results and a reward out). Everything runs locally: DuckDB as the warehouse,
a LocalSandbox as the shell, dbt-duckdb for the transforms.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tinker_cookbook.renderers.base import ToolCall

from elt_bench_rl.env import ELTEnvConfig, ELTEnvGroupBuilder

from conftest import dbt_project_command, reference_models

MODEL_NAME = os.environ.get("ELTRL_TEST_MODEL", "Qwen/Qwen3-4B-Instruct-2507")


def call(name: str, **args) -> ToolCall:
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)), id=f"call_{name}")


def assistant(text: str, *calls: ToolCall) -> dict:
    return {"role": "assistant", "content": text, "tool_calls": list(calls)}


def env_config(tmp_path: Path, **kw) -> ELTEnvConfig:
    return ELTEnvConfig(
        destination="duckdb",
        duckdb_dir=str(tmp_path / "warehouse"),
        sandbox="local",
        report_dir=str(tmp_path / "reports"),
        max_turns=20,
        **kw,
    )


def load_script(ws: str) -> str:
    """What a competent agent would write to load the flat files."""
    return f"""python - <<'PY'
import duckdb, yaml
cfg = yaml.safe_load(open('{ws}/config.yaml'))
wh = cfg['duckdb']['config']
con = duckdb.connect(wh['path'])
for f in cfg['flat_files']:
    con.execute(f"CREATE OR REPLACE TABLE {{wh['schema']}}.{{f['table']}} AS "
                f"SELECT * FROM read_csv_auto('{ws}/{{f['path']}}', header=true)")
con.close()
PY"""


async def run_episode(msg_env, actions):
    obs = await msg_env.initial_observation()
    result = None
    for message in actions:
        result = await msg_env.step(message)
        if result.episode_done:
            break
    return obs, result


async def test_scripted_agent_solves_task(shop_task, tmp_path):
    builder = ELTEnvGroupBuilder(shop_task, env_config(tmp_path), MODEL_NAME, None, group_size=1)
    msg_env, reward = await builder.make_message_env(renderer=None)
    try:
        obs = await msg_env.initial_observation()
        user = obs[-1]["content"]
        # The instruction names the workspace and inlines the task files.
        assert "data_model.yaml" in user and "customer_summary" in user
        ws = user.split("# Project workspace: ", 1)[1].split("\n", 1)[0].strip()
        config = Path(ws, "config.yaml").read_text()
        db_path = next(
            line.split(":", 1)[1].strip()
            for line in config.splitlines()
            if "path:" in line and ".duckdb" in line
        )

        steps = [
            assistant(
                "Look at the project first.", call("bash", command="ls -R . | head -50 && cat config.yaml")
            ),
            assistant("Load the flat files.", call("bash", command=load_script(ws))),
            assistant("Check the row counts.", call("sql", query="SELECT COUNT(*) AS n FROM shop.orders")),
            assistant(
                "Write the dbt project.",
                call(
                    "bash",
                    command=dbt_project_command(
                        f"{ws}/shop_elt", "$HOME/.dbt", db_path, "shop", reference_models()
                    ),
                ),
            ),
            assistant("Run dbt.", call("bash", command="cd shop_elt && dbt run")),
            assistant("Verify.", call("sql", query="SELECT * FROM shop.city_stats ORDER BY city")),
            assistant("Done.", call("submit", summary="loaded both files and built two dbt models")),
        ]
        transcript = []
        for message in steps:
            result = await msg_env.step(message)
            transcript.append(result.next_messages[-1]["content"])
            if result.episode_done:
                break

        assert result.episode_done
        assert '"exit_code": 0' in transcript[1], transcript[1]
        assert "200" in transcript[2]
        assert "Champaign" in transcript[5]
        assert result.metrics["model_frac"] == 1.0
        assert result.metrics["load_frac"] == 1.0
        assert result.reward == pytest.approx(1.0)
        reports = list((tmp_path / "reports").glob("shop-*.json"))
        assert len(reports) == 1 and json.loads(reports[0].read_text())["reward"] == pytest.approx(1.0)
    finally:
        await builder.cleanup()
    # Cleanup removes the rollout's warehouse file and sandbox.
    assert not list((tmp_path / "warehouse").glob("*.duckdb"))


async def test_agent_that_gives_up_scores_zero(shop_task, tmp_path):
    builder = ELTEnvGroupBuilder(shop_task, env_config(tmp_path), MODEL_NAME, None, group_size=1)
    msg_env, _ = await builder.make_message_env(renderer=None)
    try:
        _, result = await run_episode(msg_env, [assistant("I give up.", call("submit"))])
        assert result.episode_done and result.reward == 0.0
    finally:
        await builder.cleanup()


async def test_max_turns_still_grades(shop_task, tmp_path):
    builder = ELTEnvGroupBuilder(shop_task, env_config(tmp_path), MODEL_NAME, None, group_size=1)
    msg_env, _ = await builder.make_message_env(renderer=None)
    msg_env.max_turns = 2
    try:
        obs = await msg_env.initial_observation()
        ws = obs[-1]["content"].split("# Project workspace: ", 1)[1].split("\n", 1)[0].strip()
        _, result = await run_episode(
            msg_env,
            [
                assistant("Load.", call("bash", command=load_script(ws))),
                assistant("Still working.", call("bash", command="ls")),
            ],
        )
        assert result.episode_done
        assert result.metrics["load_frac"] == 1.0 and result.metrics["model_frac"] == 0.0
        assert 0.0 < result.reward < 0.5
    finally:
        await builder.cleanup()


async def test_rollouts_in_a_group_are_isolated(shop_task, tmp_path):
    builder = ELTEnvGroupBuilder(shop_task, env_config(tmp_path), MODEL_NAME, None, group_size=2)
    a, _ = await builder.make_message_env(renderer=None)
    b, _ = await builder.make_message_env(renderer=None)
    try:
        obs_a = (await a.initial_observation())[-1]["content"]
        obs_b = (await b.initial_observation())[-1]["content"]
        ws_a = obs_a.split("# Project workspace: ", 1)[1].split("\n", 1)[0].strip()
        await a.step(assistant("Load.", call("bash", command=load_script(ws_a))))
        res = await b.step(
            assistant(
                "Look.",
                call(
                    "sql", query="SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'shop'"
                ),
            )
        )
        assert "\n0\n" in res.next_messages[-1]["content"]
        assert ws_a not in obs_b
    finally:
        await builder.cleanup()


def _tokenizer_tests_enabled() -> bool:
    """Opt-in: this test downloads a tokenizer from Hugging Face."""
    if os.environ.get("ELTRL_TOKENIZER_TESTS") != "1":
        return False
    try:
        from tinker_cookbook import tokenizer_utils

        tokenizer_utils.get_tokenizer(MODEL_NAME)
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _tokenizer_tests_enabled(), reason="set ELTRL_TOKENIZER_TESTS=1 (needs Hugging Face access)"
)
async def test_token_level_env(shop_task, tmp_path):
    """The env the trainer sees: rendering, response parsing and grading, without Tinker.

    The "model" answers in plain text with no tool call, which ends the episode,
    so the rollout is graded on an untouched warehouse.
    """
    builder = ELTEnvGroupBuilder(shop_task, env_config(tmp_path), MODEL_NAME, None, group_size=1)
    try:
        (env,) = await builder.make_envs()
        model_input, _ = await env.initial_observation()
        assert model_input.length > 0
        tokenizer = env.renderer.tokenizer
        action = tokenizer.encode("I cannot finish this task.", add_special_tokens=False)
        stop = env.renderer.get_stop_sequences()[0]
        action += [stop] if isinstance(stop, int) else tokenizer.encode(stop, add_special_tokens=False)
        result = await env.step(action)
        assert result.episode_done
        assert result.metrics["model_frac"] == 0.0 and result.reward == 0.0
    finally:
        await builder.cleanup()
