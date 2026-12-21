"""Check the plumbing of an official-task rollout without a model.

A scripted agent takes the same path a policy would on a real ELT-Bench task
(Docker sandbox, a fresh Snowflake namespace, Airbyte, the grader and cleanup)
but only looks around and submits, so no Tinker account is needed. Use it
before spending model tokens: every check below has to pass for a real
rollout to have a chance. The expected reward is 0, since nothing is built.

    python scripts/smoke_official.py bench_root=~/ELT-Bench \\
      gt_root=~/ELT-Bench/ground_truth/gt_snowflake task=address \\
      env.destination=snowflake env.destination_credential=~/snowflake_admin.json \\
      env.airbyte_credential=~/ELT-Bench/setup/airbyte/airbyte_credential.json
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import chz
from tinker_cookbook.renderers.base import ToolCall

from elt_bench_rl.env import ELTEnvConfig, ELTEnvGroupBuilder
from elt_bench_rl.tasks import load_tasks

# Reads the Airbyte login the agent was given and asks Airbyte for its
# workspaces, from inside the sandbox, exactly as Terraform will.
AIRBYTE_CHECK = r"""python3 - <<'PY'
import base64, urllib.request, yaml
c = yaml.safe_load(open('config.yaml'))['Airbyte']['config']
url = c['server_url'].rstrip('/') + '/workspaces'
auth = base64.b64encode(f"{c['username']}:{c['password']}".encode()).decode()
req = urllib.request.Request(url, headers={'Authorization': 'Basic ' + auth})
try:
    status = urllib.request.urlopen(req, timeout=30).status
except Exception as e:
    status = getattr(e, 'code', type(e).__name__)
print('airbyte', url, status)
PY"""


@chz.chz
class SmokeConfig:
    bench_root: str
    gt_root: str
    task: str = "address"
    env: ELTEnvConfig = chz.field(default_factory=ELTEnvConfig)
    out_dir: str = "runs/smoke"


def _call(name: str, **args) -> ToolCall:
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)), id=f"call_{name}")


# (label, tool, arguments, text the output must contain)
COMMON_CHECKS = [
    ("rollout's warehouse login", "sql", {"query": "SELECT 1 AS ok"}, "ok"),
]
AIRBYTE_CHECKS = [
    (
        "tools in the sandbox",
        "bash",
        {
            "command": "ls && terraform version | head -1 && dbt --version > /tmp/dbt-version 2>&1; head -3 /tmp/dbt-version"
        },
        "Terraform",
    ),
    ("Airbyte from the sandbox", "bash", {"command": AIRBYTE_CHECK}, " 200"),
    (
        "Terraform provider download",
        "bash",
        {
            "command": "cd elt && terraform init -input=false -no-color > /tmp/tf-init.log 2>&1; "
            "grep -E 'successfully initialized|Error' /tmp/tf-init.log"
        },
        "successfully initialized",
    ),
]


def _passed(tool: str, output: str, expect: str) -> bool:
    if tool == "bash":
        try:
            result = json.loads(output)
        except ValueError:
            return False
        return result.get("exit_code") == 0 and expect in result.get("stdout", "")
    return '"error"' not in output and expect.lower() in output.lower()  # Snowflake upper-cases names


async def run(cfg: SmokeConfig) -> int:
    (task,) = load_tasks(cfg.bench_root, cfg.env.destination, cfg.gt_root, only=[cfg.task]) or [None]
    if task is None:
        raise SystemExit(f"Task {cfg.task!r} not found (or it has no ground truth)")
    out_dir = Path(cfg.out_dir) / f"{cfg.task}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    env_cfg = chz.replace(cfg.env, report_dir=str(out_dir))

    builder = ELTEnvGroupBuilder(task, env_cfg, "none", None, group_size=1)
    failures = 0
    try:
        print("Setting up the sandbox, the warehouse namespace and the project base ...")
        msg_env, _ = await builder.make_message_env(renderer=None)
        await msg_env.initial_observation()
        print("  ok\n")
        checks = AIRBYTE_CHECKS + COMMON_CHECKS if builder._destination.loader == "airbyte" else COMMON_CHECKS
        for label, tool, args, expect in checks:
            step = {"role": "assistant", "content": label, "tool_calls": [_call(tool, **args)]}
            result = await msg_env.step(step)
            output = result.next_messages[-1]["content"]
            ok = _passed(tool, output, expect)
            failures += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] {label}\n{output.strip()[:1500]}\n")
        step = {"role": "assistant", "content": "done", "tool_calls": [_call("submit", summary="smoke test")]}
        result = await msg_env.step(step)
        failures += not result.episode_done
        print(
            f"[{'PASS' if result.episode_done else 'FAIL'}] grader ran: reward={result.reward:.3f} "
            "(0 is expected, nothing was built)"
        )
    finally:
        print("Cleaning up the namespace, Airbyte resources and sandbox ...")
        await builder.cleanup()
    print(
        f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}"
        f" - grade report in {out_dir}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(run(chz.entrypoint(SmokeConfig))))
