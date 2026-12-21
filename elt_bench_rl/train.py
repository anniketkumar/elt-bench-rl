"""RL training on ELT-Bench with Tinker.

    python -m elt_bench_rl.train \\
        bench_root=~/ELT-Bench gt_root=~/ELT-Bench/ground_truth/gt_snowflake \\
        env.destination=snowflake env.destination_credential=~/snowflake_admin.json \\
        env.airbyte_credential=~/ELT-Bench/setup/airbyte/airbyte_credential.json \\
        groups_per_batch=4 group_size=4 max_steps=1

Every option is a chz field below (``env.*`` are the environment options in
``elt_bench_rl.env.ELTEnvConfig``).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

import chz
from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.rl.train import AsyncConfig, Config, main

from elt_bench_rl.env import ELTDatasetBuilder, ELTEnvConfig
from elt_bench_rl.tasks import load_tasks, split_tasks

logger = logging.getLogger(__name__)


@chz.chz
class CLIConfig:
    # Benchmark
    bench_root: str
    gt_root: str
    tasks: str | None = None  # comma-separated task names; default: all
    num_eval_tasks: int = 0
    epochs: int = 1

    env: ELTEnvConfig = chz.field(default_factory=ELTEnvConfig)

    # Model
    model_name: str = "Qwen/Qwen3.6-35B-A3B"
    lora_rank: int = 32
    renderer_name: str | None = None
    load_checkpoint_path: str | None = None

    # RL
    group_size: int = 4
    groups_per_batch: int = 4
    learning_rate: float = 1e-5
    max_tokens: int = 16384  # reasoning models think at length before a tool call
    temperature: float = 1.0
    kl_penalty_coef: float = 0.0
    num_substeps: int = 1
    loss_fn: str = "importance_sampling"
    remove_constant_reward_groups: bool = True
    max_steps: int | None = None
    seed: int = 0
    # Off-policy steps allowed while slow rollouts finish (None = synchronous).
    max_steps_off_policy: int | None = None

    # Logging
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    eval_every: int = 10
    save_every: int = 10
    base_url: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"


async def cli_main(cli: CLIConfig) -> None:
    only = [t.strip() for t in cli.tasks.split(",")] if cli.tasks else None
    tasks = load_tasks(cli.bench_root, cli.env.destination, cli.gt_root, only=only)
    if not tasks:
        raise SystemExit("No tasks loaded; check bench_root, gt_root and env.destination.")
    train_tasks, eval_tasks = split_tasks(tasks, cli.num_eval_tasks, seed=0)
    logger.info("Training on %d tasks, evaluating on %d", len(train_tasks), len(eval_tasks))

    renderer_name = await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
        model_name=cli.model_name,
        explicit_renderer_name=cli.renderer_name,
        load_checkpoint_path=cli.load_checkpoint_path,
        base_url=cli.base_url,
    )

    run_name = (
        f"eltbench-{cli.env.destination}-{cli.env.mode}-{cli.model_name.replace('/', '-')}-"
        f"g{cli.group_size}b{cli.groups_per_batch}-lr{cli.learning_rate}-"
        f"{datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    log_path = cli.log_path or cli_utils.runs_path("elt_bench_rl", run_name)
    env_cfg = cli.env
    if env_cfg.report_dir is None:
        env_cfg = chz.replace(env_cfg, report_dir=str(Path(log_path) / "grades"))

    dataset_builder = ELTDatasetBuilder(
        tasks=train_tasks,
        env=env_cfg,
        batch_size=cli.groups_per_batch,
        group_size=cli.group_size,
        model_name=cli.model_name,
        renderer_name=renderer_name,
        eval_tasks=eval_tasks or None,
        seed=cli.seed,
        epochs=cli.epochs,
    )

    config = Config(
        learning_rate=cli.learning_rate,
        dataset_builder=dataset_builder,
        model_name=cli.model_name,
        recipe_name="elt_bench_rl",
        renderer_name=renderer_name,
        lora_rank=cli.lora_rank,
        max_tokens=cli.max_tokens,
        temperature=cli.temperature,
        loss_fn=cli.loss_fn,  # type: ignore[arg-type]
        kl_penalty_coef=cli.kl_penalty_coef,
        num_substeps=cli.num_substeps,
        remove_constant_reward_groups=cli.remove_constant_reward_groups,
        log_path=log_path,
        wandb_project=cli.wandb_project,
        wandb_name=cli.wandb_name or run_name,
        base_url=cli.base_url,
        load_checkpoint_path=cli.load_checkpoint_path,
        eval_every=cli.eval_every,
        save_every=cli.save_every,
        max_steps=cli.max_steps,
        async_config=AsyncConfig(
            max_steps_off_policy=cli.max_steps_off_policy,
            groups_per_batch=cli.groups_per_batch,
        )
        if cli.max_steps_off_policy is not None
        else None,
        # One broken sandbox or warehouse hiccup should drop a group, not the run.
        catch_group_errors=True,
    )

    cli_utils.check_log_dir(log_path, behavior_if_exists=cli.behavior_if_log_dir_exists)
    await main(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(cli_main(chz.entrypoint(CLIConfig)))
