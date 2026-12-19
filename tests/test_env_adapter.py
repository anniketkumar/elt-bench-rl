"""ELTEnv: the token-level adapter grades every way an episode can end.

The renderer is mocked (as in tinker-cookbook's own message_env tests), so no
tokenizer download is needed.
"""

from __future__ import annotations

import json
import shlex
from unittest.mock import MagicMock

import pytest
import tinker
from tinker_cookbook.renderers.base import ParseTermination, ToolCall

from elt_bench_rl.env import ELTEnv, ELTEnvConfig, ELTEnvGroupBuilder


def renderer_returning(message: dict, prompt_lengths: list[int]) -> MagicMock:
    renderer = MagicMock()
    renderer.build_generation_prompt = MagicMock(
        side_effect=[tinker.ModelInput.from_ints(list(range(n))) for n in prompt_lengths]
    )
    renderer.get_stop_sequences = MagicMock(return_value=["<stop>"])
    renderer.parse_response = MagicMock(return_value=(message, ParseTermination.STOP_SEQUENCE))
    return renderer


def tool_message(name: str, **args) -> dict:
    tc = ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)), id="c1")
    return {"role": "assistant", "content": "", "tool_calls": [tc]}


async def make_env(task, tmp_path, message, prompt_lengths, max_trajectory_tokens=10_000):
    cfg = ELTEnvConfig(destination="duckdb", duckdb_dir=str(tmp_path / "wh"), sandbox="local", max_turns=10)
    builder = ELTEnvGroupBuilder(task, cfg, "unused", None, group_size=1)
    msg_env, reward = await builder.make_message_env(renderer=None)
    env = ELTEnv(
        renderer=renderer_returning(message, prompt_lengths),
        message_env=msg_env,
        terminate_on_parse_error=False,
        max_trajectory_tokens=max_trajectory_tokens,
        context_overflow_reward=-0.1,
        eltrl_reward=reward,
    )
    return builder, env, msg_env


def load_message(msg_env) -> dict:
    ws = msg_env.initial_messages[-1]["content"].split("# Project workspace: ", 1)[1].split("\n", 1)[0]
    code = (
        "import duckdb, yaml\n"
        f"cfg = yaml.safe_load(open('{ws}/config.yaml'))\n"
        "wh = cfg['duckdb']['config']\n"
        "con = duckdb.connect(wh['path'])\n"
        "for f in cfg['flat_files']:\n"
        f"    con.execute(f\"CREATE TABLE {{wh['schema']}}.{{f['table']}} AS SELECT * FROM read_csv_auto('{ws}/{{f['path']}}')\")\n"
    )
    return tool_message("bash", command=f"python -c {shlex.quote(code)}")


async def test_context_overflow_is_graded_and_penalised(shop_task, tmp_path):
    builder, env, msg_env = await make_env(shop_task, tmp_path, {}, [10, 500], max_trajectory_tokens=100)
    env.renderer.parse_response.return_value = (load_message(msg_env), ParseTermination.STOP_SEQUENCE)
    try:
        await env.initial_observation()
        result = await env.step([1, 2, 3])
        assert result.episode_done
        assert result.metrics["context_overflow"] == 1.0
        assert result.metrics["load_frac"] == 1.0
        assert result.metrics["reward"] > 0
        assert result.reward == pytest.approx(-0.1 + result.metrics["reward"])
    finally:
        await builder.cleanup()


async def test_truncated_generation_is_graded(shop_task, tmp_path):
    builder, env, _ = await make_env(shop_task, tmp_path, {}, [10])
    try:
        await env.initial_observation()
        result = await env.step([1, 2, 3], extra={"stop_reason": "length"})
        assert result.episode_done
        assert "model_frac" in result.metrics
        assert result.reward == pytest.approx(-0.1)
    finally:
        await builder.cleanup()


async def test_submit_is_graded_exactly_once(shop_task, tmp_path):
    builder, env, msg_env = await make_env(shop_task, tmp_path, tool_message("submit"), [10, 20])
    calls = 0
    original = msg_env.reward_fn.grader.grade

    async def counting_grade():
        nonlocal calls
        calls += 1
        return await original()

    msg_env.reward_fn.grader.grade = counting_grade
    try:
        await env.initial_observation()
        result = await env.step([1, 2, 3])
        assert result.episode_done and result.reward == 0.0
        assert calls == 1
    finally:
        await builder.cleanup()
