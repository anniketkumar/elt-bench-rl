"""ELT-Bench as a tinker-cookbook RL environment.

One task = one ``ELTEnvGroupBuilder``. For every rollout in the group it
creates a sandbox, a private warehouse namespace and a copy of the task's
project base, and wires them to the agent's tools and the grader. The shape
follows ``tinker_cookbook/recipes/harbor_rl/harbor_env.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import chz
import yaml
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl import types
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv

from elt_bench_rl.airbyte import AirbyteSettings, AirbyteVerifier
from elt_bench_rl.destinations import Destination, Namespace, make_destination
from elt_bench_rl.grading import Grader, GradingConfig, RewardWeights, TaskMode
from elt_bench_rl.prompts import SYSTEM_PROMPT, project_overview, task_instruction
from elt_bench_rl.sandbox import DockerSandbox, LocalSandbox, WorkspaceSandbox
from elt_bench_rl.tasks import ELTTask

logger = logging.getLogger(__name__)

SandboxFactory = Callable[[], Awaitable[WorkspaceSandbox]]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@chz.chz
class ELTEnvConfig:
    """Everything needed to build environments, as plain picklable values."""

    destination: str = "snowflake"
    # Admin credential JSON for credentialed warehouses (see destinations/snowflake.py).
    destination_credential: str | None = None
    # Snowflake database with pre-loaded source schemas, for transform-only mode.
    source_database: str | None = None
    duckdb_dir: str | None = None

    mode: TaskMode = "full"

    sandbox: str = "docker"  # "docker" or "local"
    docker_image: str = "elt-swe"
    docker_networks: tuple[str, ...] = ("elt-docker_elt_network", "kind")
    docker_cpus: float = 2.0
    docker_memory: str = "4g"

    # Airbyte credentials JSON (ELT-Bench's setup/airbyte/airbyte_credential.json):
    # {"username", "password", "workspace_id", "api_definition_id"}.
    airbyte_credential: str | None = None
    # Airbyte API as seen from the trainer (the task config holds the in-network URL).
    airbyte_api_url: str = "http://localhost:8000/api/public/v1"
    # Airbyte server URL written into the agent's config.yaml. None keeps the task's own
    # (http://airbyte-abctl-control-plane:80/...); set it to point the agent at a proxy.
    airbyte_agent_url: str | None = None
    verify_airbyte: bool = True

    max_turns: int = 80
    command_timeout: int = 600
    max_output_chars: int = 12000
    max_trajectory_tokens: int = 64 * 1024
    max_generation_tokens: int | None = 16384
    context_overflow_reward: float = -0.1
    failed_parse_reward: float = -0.1

    reward_load: float = 0.2
    reward_model: float = 0.5
    reward_column: float = 0.3
    reward_process: float = 0.1
    rebuild_models: bool = True
    perturbation_prob: float = 1.0
    dbt_timeout: int = 900

    # Where per-rollout grade reports are written (JSON); None disables.
    report_dir: str | None = None

    def make_destination(self) -> Destination:
        if self.destination == "duckdb":
            return make_destination("duckdb", root_dir=self.duckdb_dir)
        if self.destination_credential is None:
            raise ValueError(f"destination={self.destination} needs destination_credential")
        kwargs = {"credential_path": self.destination_credential}
        if self.destination == "snowflake":
            kwargs["source_database"] = self.source_database
        return make_destination(self.destination, **kwargs)

    def grading_config(self) -> GradingConfig:
        return GradingConfig(
            weights=RewardWeights(
                load=self.reward_load,
                model=self.reward_model,
                column=self.reward_column,
                process=self.reward_process,
            ),
            mode=self.mode,
            rebuild_models=self.rebuild_models,
            perturbation_prob=self.perturbation_prob,
            dbt_timeout=self.dbt_timeout,
        )

    def airbyte_credentials(self) -> dict | None:
        if not self.airbyte_credential:
            return None
        return json.loads(Path(self.airbyte_credential).expanduser().read_text())

    def airbyte_verifier(self) -> AirbyteVerifier | None:
        creds = self.airbyte_credentials()
        if not (self.verify_airbyte and creds and self.mode == "full"):
            return None
        return AirbyteVerifier(
            AirbyteSettings(
                api_url=self.airbyte_api_url,
                username=creds["username"],
                password=creds["password"],
                workspace_id=creds["workspace_id"],
            )
        )

    async def make_sandbox(self) -> WorkspaceSandbox:
        if self.sandbox == "local":
            return await LocalSandbox.create()
        if self.sandbox == "docker":
            return await DockerSandbox.create(
                image=self.docker_image,
                networks=list(self.docker_networks),
                cpus=self.docker_cpus,
                memory=self.docker_memory,
            )
        raise ValueError(f"Unknown sandbox {self.sandbox!r}")


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------


def _fill_airbyte(config: dict, creds: dict | None, server_url: str | None = None) -> dict:
    """Fill in the Airbyte login, as ELT-Bench's setup/write_config.py does."""
    if not creds or "Airbyte" not in config:
        return config
    airbyte = dict(config["Airbyte"].get("config", {}))
    for key in ("username", "password", "workspace_id"):
        if key in creds:
            airbyte[key] = creds[key]
    if server_url:
        airbyte["server_url"] = server_url
    if "custom_api" in config and "api_definition_id" in creds:
        airbyte["custom_api_definition_id"] = creds["api_definition_id"]
    config = dict(config)
    config["Airbyte"] = {**config["Airbyte"], "config": airbyte}
    return config


def build_project_base(
    task: ELTTask, destination: Destination, ns: Namespace, cfg: ELTEnvConfig, out_dir: Path
) -> None:
    """Write the files the agent starts with into ``out_dir``.

    Full mode mirrors ELT-Bench's generated inputs: config.yaml, data_model.yaml,
    schemas/, documentation/, check_job_status.py and elt/main.tf. Transform-only
    mode keeps data_model.yaml, schemas/ and the destination block of config.yaml,
    like the benchmark's transformation-only study.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    config = destination.fill_config(task.config, ns)
    shutil.copy2(task.task_dir / "data_model.yaml", out_dir / "data_model.yaml")
    if task.schema_dir.is_dir():
        shutil.copytree(task.schema_dir, out_dir / "schemas", dirs_exist_ok=True)

    if cfg.mode == "transform_only":
        config = {destination.name: config[destination.name]}
    else:
        config = _fill_airbyte(config, cfg.airbyte_credentials(), cfg.airbyte_agent_url)
        # Local sources and any other task files (ELT-Bench tasks have none).
        for item in task.task_dir.iterdir():
            if item.name not in ("config.yaml", "data_model.yaml"):
                dst = out_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst)
        if destination.loader == "airbyte":
            docs = task.bench_root / "documentation"
            if docs.is_dir():
                shutil.copytree(docs, out_dir / "documentation", dirs_exist_ok=True)
            setup = task.bench_root / "setup"
            if (setup / "check_job_status.py").exists():
                shutil.copy2(setup / "check_job_status.py", out_dir / "check_job_status.py")
            (out_dir / "elt").mkdir(exist_ok=True)
            if (setup / "main.tf").exists():
                shutil.copy2(setup / "main.tf", out_dir / "elt" / "main.tf")

    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def _listing(root: Path, max_entries: int = 200) -> list[str]:
    entries = sorted(str(p.relative_to(root)) + ("/" if p.is_dir() else "") for p in root.rglob("*"))
    if len(entries) > max_entries:
        entries = entries[:max_entries] + [f"... {len(entries) - max_entries} more"]
    return entries


# ---------------------------------------------------------------------------
# Reward and env
# ---------------------------------------------------------------------------


class ELTReward:
    """Grades the rollout once, however the episode ended."""

    def __init__(self, grader: Grader, report_dir: Path | None = None):
        self.grader = grader
        self.report_dir = report_dir
        self.graded = False
        self.report = None

    async def __call__(self, history: list[Message]) -> tuple[float, dict[str, float]]:
        self.graded = True
        report = await self.grader.grade()
        self.report = report
        if self.report_dir is not None:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            path = self.report_dir / f"{report.task}-{self.grader.ns.id}-{int(time.time())}.json"
            path.write_text(report.to_json())
        logger.info(
            "Graded %s: reward=%.3f load=%.2f models=%.2f columns=%.2f dbt_ok=%s",
            report.task,
            report.reward,
            report.load_frac,
            report.model_frac,
            report.column_frac,
            report.dbt_run_ok,
        )
        return report.reward, report.metrics()


class ELTEnv(EnvFromMessageEnv):
    """EnvFromMessageEnv that also grades episodes ending on context overflow,
    a truncated generation or a parse error.

    The cookbook adapter ends those episodes with a flat penalty and never calls
    the reward function. Here the warehouse is graded as well and the penalty
    is added on top, so running out of context neither erases real progress
    nor becomes a way to dodge a bad grade.
    """

    def __init__(self, *args, eltrl_reward: ELTReward, **kwargs):
        super().__init__(*args, **kwargs)
        self._eltrl_reward = eltrl_reward

    async def step(self, action: types.Action, *, extra: types.ActionExtra | None = None) -> types.StepResult:
        result = await super().step(action, extra=extra)
        if result.episode_done and not self._eltrl_reward.graded:
            history = getattr(self.message_env, "history", [])
            reward, metrics = await self._eltrl_reward(history)
            result = replace(result, reward=result.reward + reward, metrics={**result.metrics, **metrics})
        return result


@dataclass
class _Rollout:
    sandbox: WorkspaceSandbox
    namespace: Namespace


class ELTEnvGroupBuilder(EnvGroupBuilder):
    def __init__(
        self,
        task: ELTTask,
        cfg: ELTEnvConfig,
        model_name: str,
        renderer_name: str | None,
        group_size: int,
        sandbox_factory: SandboxFactory | None = None,
    ):
        self.task = task
        self.cfg = cfg
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.group_size = group_size
        self.sandbox_factory = sandbox_factory
        self._rollouts: list[_Rollout] = []
        self._destination: Destination | None = None

    def _renderer(self) -> Renderer:
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        name = self.renderer_name or model_info.get_recommended_renderer_name(self.model_name)
        return get_renderer(name, tokenizer)

    async def make_envs(self) -> Sequence[Env]:
        renderer = self._renderer()
        # Sandboxes and namespaces take a while to create; set the group up concurrently.
        built = await asyncio.gather(
            *(self.make_message_env(renderer) for _ in range(self.group_size)), return_exceptions=True
        )
        errors = [b for b in built if isinstance(b, BaseException)]
        if errors:
            await self.cleanup()
            raise errors[0]
        return [
            ELTEnv(
                renderer=renderer,
                message_env=msg_env,
                failed_parse_reward=self.cfg.failed_parse_reward,
                terminate_on_parse_error=False,
                max_trajectory_tokens=self.cfg.max_trajectory_tokens,
                max_generation_tokens=self.cfg.max_generation_tokens,
                context_overflow_reward=self.cfg.context_overflow_reward,
                eltrl_reward=reward,
            )
            for msg_env, reward in built  # type: ignore[misc]
        ]

    async def make_message_env(self, renderer: Renderer | None) -> tuple[AgentToolMessageEnv, ELTReward]:
        """One rollout's message-level env. Also used directly by tests and scripts."""
        from elt_bench_rl.tools import ELTTools

        if self._destination is None:
            self._destination = self.cfg.make_destination()
        dest = self._destination

        sandbox = await (self.sandbox_factory or self.cfg.make_sandbox)()
        try:
            ns = await dest.provision(self.task)
        except Exception:
            await sandbox.cleanup()
            raise
        self._rollouts.append(_Rollout(sandbox, ns))

        if self.cfg.mode == "transform_only":
            await dest.preload_sources(ns, self.task)

        with tempfile.TemporaryDirectory(prefix="eltrl-base-") as tmp:
            base = Path(tmp)
            build_project_base(self.task, dest, ns, self.cfg, base)
            await sandbox.upload_dir(base, sandbox.workspace)
            overview = project_overview(
                sandbox.workspace,
                _listing(base),
                (base / "config.yaml").read_text(),
                (base / "data_model.yaml").read_text(),
            )

        tools = ELTTools(
            sandbox,
            dest,
            ns,
            command_timeout=self.cfg.command_timeout,
            max_output_chars=self.cfg.max_output_chars,
        )
        grader = Grader(
            self.task,
            dest,
            ns,
            sandbox,
            config=self.cfg.grading_config(),
            airbyte=self.cfg.airbyte_verifier() if dest.loader == "airbyte" else None,
        )
        reward = ELTReward(grader, Path(self.cfg.report_dir) if self.cfg.report_dir else None)

        instruction = task_instruction(self.cfg.mode, dest.loader, sandbox.workspace, dest.prompt_notes(ns))
        user_message = f"{instruction}\n\n{overview}"
        if renderer is not None:
            prefix = renderer.create_conversation_prefix_with_tools(
                tools=[t.to_spec() for t in tools.all], system_prompt=SYSTEM_PROMPT
            )
        else:
            prefix = [{"role": "system", "content": SYSTEM_PROMPT}]
        initial_messages: list[Message] = [*prefix, {"role": "user", "content": user_message}]

        msg_env = AgentToolMessageEnv(
            tools=tools.all,
            initial_messages=initial_messages,
            max_turns=self.cfg.max_turns,
            reward_fn=reward,
            failed_parse_reward=self.cfg.failed_parse_reward,
            terminate_on_parse_error=False,
            tool_execution="sequential",  # shell commands must run in the order given
        )
        return msg_env, reward

    async def cleanup(self) -> None:
        verifier = self.cfg.airbyte_verifier()
        for r in self._rollouts:
            if verifier is not None:
                await verifier.delete_for_database(r.namespace.database)
            try:
                if self._destination is not None:
                    await self._destination.teardown(r.namespace)
            except Exception as e:
                logger.warning("Teardown of %s failed: %s", r.namespace.id, e)
            try:
                await r.sandbox.cleanup()
            except Exception as e:
                logger.warning("Sandbox cleanup failed: %s", e)
        self._rollouts.clear()

    def logging_tags(self) -> list[str]:
        return ["elt_bench", self.cfg.destination, self.cfg.mode]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ELTDataset(RLDataset):
    def __init__(self, builders: Sequence[ELTEnvGroupBuilder], batch_size: int):
        self.builders = list(builders)
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[ELTEnvGroupBuilder]:
        return self.builders[index * self.batch_size : (index + 1) * self.batch_size]

    def __len__(self) -> int:
        return (len(self.builders) + self.batch_size - 1) // self.batch_size


@chz.chz
class ELTDatasetBuilder(RLDatasetBuilder):
    tasks: list[ELTTask]
    env: ELTEnvConfig
    batch_size: int
    group_size: int
    model_name: str
    renderer_name: str | None = None
    eval_tasks: list[ELTTask] | None = None
    seed: int = 0
    epochs: int = 1

    def _builders(self, tasks: list[ELTTask], group_size: int) -> list[ELTEnvGroupBuilder]:
        return [
            ELTEnvGroupBuilder(task, self.env, self.model_name, self.renderer_name, group_size)
            for task in tasks
        ]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        import random

        ordered: list[ELTTask] = []
        for epoch in range(self.epochs):
            ordered += random.Random(self.seed + epoch).sample(self.tasks, len(self.tasks))
        train = ELTDataset(self._builders(ordered, self.group_size), self.batch_size)
        if not self.eval_tasks:
            return train, None
        return train, ELTDataset(self._builders(self.eval_tasks, 1), self.batch_size)
