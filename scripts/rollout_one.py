"""Run one rollout of a Tinker-hosted model on one ELT-Bench task and grade it.

No training happens here; this is the "credentialed rollout" check and a quick
way to look at what the model does on a task.

    python scripts/rollout_one.py \\
        bench_root=~/ELT-Bench gt_root=~/ELT-Bench/ground_truth/gt_snowflake task=address \\
        env.destination=snowflake env.destination_credential=~/snowflake_admin.json \\
        env.airbyte_credential=~/ELT-Bench/setup/airbyte/airbyte_credential.json

The transcript (every message and tool result) and the grade report are
written to ``out_dir``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

import chz
import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.rollouts import do_single_rollout

from elt_bench_rl.env import ELTEnvConfig, ELTEnvGroupBuilder
from elt_bench_rl.tasks import load_tasks

logger = logging.getLogger(__name__)


@chz.chz
class RolloutConfig:
    bench_root: str
    gt_root: str
    task: str
    env: ELTEnvConfig = chz.field(default_factory=ELTEnvConfig)
    model_name: str = "Qwen/Qwen3.6-35B-A3B"
    model_path: str | None = None  # a tinker:// checkpoint, to roll out a trained policy
    renderer_name: str | None = None
    max_tokens: int = 16384  # reasoning models think at length before a tool call
    temperature: float = 1.0
    base_url: str | None = None
    out_dir: str = "runs/rollouts"


def _jsonable(message: dict) -> dict:
    out = {}
    for k, v in message.items():
        if k == "tool_calls":
            out[k] = [tc.model_dump() if hasattr(tc, "model_dump") else str(tc) for tc in v]
        else:
            out[k] = v if isinstance(v, str | int | float | type(None) | list | dict) else str(v)
    return out


async def run(cfg: RolloutConfig) -> float:
    (task,) = load_tasks(cfg.bench_root, cfg.env.destination, cfg.gt_root, only=[cfg.task]) or [None]
    if task is None:
        raise SystemExit(f"Task {cfg.task!r} not found (or it has no ground truth)")

    out_dir = Path(cfg.out_dir) / f"{cfg.task}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = chz.replace(cfg.env, report_dir=str(out_dir))

    service = tinker.ServiceClient(base_url=cfg.base_url)
    sampling_client = await service.create_sampling_client_async(
        model_path=cfg.model_path, base_model=cfg.model_name
    )
    policy = TinkerTokenCompleter(sampling_client, max_tokens=cfg.max_tokens, temperature=cfg.temperature)

    builder = ELTEnvGroupBuilder(task, env_cfg, cfg.model_name, cfg.renderer_name, group_size=1)
    try:
        (env,) = await builder.make_envs()
        trajectory = await do_single_rollout(policy, env)
        history = env.message_env.history
        (out_dir / "transcript.json").write_text(json.dumps([_jsonable(m) for m in history], indent=2))
    finally:
        await builder.cleanup()

    total = sum(t.reward for t in trajectory.transitions)
    final_metrics = trajectory.transitions[-1].metrics if trajectory.transitions else {}
    summary = {
        "task": cfg.task,
        "model": cfg.model_path or cfg.model_name,
        "turns": len(trajectory.transitions),
        "stop_reason": trajectory.stop_reason,
        "return": total,
        "metrics": final_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(f"Transcript and grade report in {out_dir}")
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(chz.entrypoint(RolloutConfig)))
