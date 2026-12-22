"""Execution-based grading of a finished rollout.

The grader looks only at system state (warehouse tables, Airbyte's job
history, the dbt project on disk) and never at what the agent *said* it did.

Order of operations
-------------------
1. Stage 1 (extract & load): every source table must exist in the rollout's
   task schema with exactly the expected row count. With an Airbyte verifier,
   the table must also come from a stream with a succeeded Airbyte sync and
   carry Airbyte's ``_airbyte_extracted_at`` column.
2. Rebuild: the grader drops the target models, then runs the agent's dbt
   project itself, with a profile it writes, against the rollout's namespace.
   Only models that this rebuild produces are graded, so tables the agent
   created by hand do not count.
3. Stage 2 (transform): each model is compared with the ground truth using the
   benchmark's comparator (unique-key sort, typed numeric comparison, extra
   columns allowed).
4. Anti-hard-coding checks on every model that earns credit (an exact match
   or at least one matching column): the model's SQL must read from a source
   table, and (with probability ``perturbation_prob``) the grader deletes half
   the rows of every source table, rebuilds once more and requires the model's
   output to change. Checking only exact matches would leave hard-coded,
   nearly right models collecting partial column credit.
5. Reward: see :class:`RewardWeights`.
"""

from __future__ import annotations

import json
import logging
import random
import re
import shlex
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import pandas as pd
import yaml

from elt_bench_rl.airbyte import AirbyteVerifier
from elt_bench_rl.compare import TableComparison, compare_tables, frames_identical
from elt_bench_rl.destinations.base import Destination, Namespace
from elt_bench_rl.sandbox import WorkspaceSandbox
from elt_bench_rl.tasks import ELTTask

logger = logging.getLogger(__name__)

TaskMode = Literal["full", "transform_only"]
AIRBYTE_EXTRACTED_AT = "_airbyte_extracted_at"


@dataclass(frozen=True)
class RewardWeights:
    """How the reward in [0, 1] is assembled.

    outcome = (load * load_frac + model * model_frac + column * column_frac) / sum
    reward  = (1 - process) * outcome + process * milestone_frac

    ``model_frac`` is the benchmark's own success measure (fraction of data
    models that match exactly). ``column_frac`` gives partial credit for
    matching columns so that early in training a group of rollouts does not
    all score 0, which would give GRPO-style advantages nothing to work with.
    Set ``column=0`` to train on the strict benchmark metric only.
    In transform-only mode the load term is dropped.
    """

    load: float = 0.2
    model: float = 0.5
    column: float = 0.3
    process: float = 0.1


@dataclass(frozen=True)
class GradingConfig:
    weights: RewardWeights = RewardWeights()
    mode: TaskMode = "full"
    rebuild_models: bool = True
    perturbation_prob: float = 1.0
    dbt_timeout: int = 900
    seed: int | None = None


@dataclass
class TableLoadResult:
    table: str
    expected_rows: int
    found: bool = False
    rows: int | None = None
    airbyte_synced: bool | None = None
    has_airbyte_columns: bool | None = None
    ok: bool = False


@dataclass
class ModelResult:
    model: str
    exists: bool = False
    has_required_columns: bool = False
    comparison: TableComparison | None = None
    references_sources: bool | None = None
    data_dependent: bool | None = None  # None: not checked
    hardcoded: bool = False

    @property
    def correct(self) -> bool:
        return bool(self.comparison and self.comparison.match and not self.hardcoded)

    @property
    def column_score(self) -> float:
        if self.comparison is None or self.hardcoded:
            return 0.0
        return self.comparison.column_score

    @property
    def earns_credit(self) -> bool:
        """Would this model add to the reward? Such models get the anti-hard-coding checks."""
        return self.column_score > 0


@dataclass
class GradeReport:
    task: str
    mode: TaskMode
    loads: list[TableLoadResult] = field(default_factory=list)
    models: list[ModelResult] = field(default_factory=list)
    dbt_project: str | None = None
    dbt_run_ok: bool = False
    dbt_output_tail: str = ""
    perturbation_checked: bool = False
    milestones: dict[str, float] = field(default_factory=dict)
    load_frac: float = 0.0
    model_frac: float = 0.0
    column_frac: float = 0.0
    outcome: float = 0.0
    reward: float = 0.0
    seconds: float = 0.0
    error: str | None = None
    airbyte_error: str | None = None  # job history unavailable: no load credited

    @property
    def any_hardcoded(self) -> bool:
        return any(m.hardcoded for m in self.models)

    def metrics(self) -> dict[str, float]:
        return {
            "reward": self.reward,
            "outcome": self.outcome,
            "load_frac": self.load_frac,
            "stage1_success": float(bool(self.loads) and all(t.ok for t in self.loads)),
            "model_frac": self.model_frac,
            "all_models_correct": float(bool(self.models) and all(m.correct for m in self.models)),
            "column_frac": self.column_frac,
            "dbt_run_ok": float(self.dbt_run_ok),
            "hardcoded_models": float(sum(m.hardcoded for m in self.models)),
            "perturbation_checked": float(self.perturbation_checked),
            "grading_error": float(self.error is not None),
            "airbyte_check_error": float(self.airbyte_error is not None),
            "grading_seconds": self.seconds,
            **{f"milestone/{k}": v for k, v in self.milestones.items()},
        }

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


class Grader:
    def __init__(
        self,
        task: ELTTask,
        destination: Destination,
        namespace: Namespace,
        sandbox: WorkspaceSandbox,
        config: GradingConfig = GradingConfig(),
        airbyte: AirbyteVerifier | None = None,
    ):
        self.task = task
        self.dest = destination
        self.ns = namespace
        self.sandbox = sandbox
        self.config = config
        self.airbyte = airbyte
        self.airbyte_error: str | None = None
        self.rng = random.Random(config.seed)

    # ------------------------------------------------------------------ public

    async def grade(self) -> GradeReport:
        start = time.monotonic()
        report = GradeReport(task=self.task.name, mode=self.config.mode)
        try:
            await self._grade(report)
        except Exception as e:  # a grader bug must not crash training; it scores 0
            logger.exception("Grading %s failed", self.task.name)
            report.error = f"{type(e).__name__}: {e}"
            report.reward = report.outcome = 0.0
        report.seconds = time.monotonic() - start
        return report

    # ---------------------------------------------------------------- stages

    async def _grade(self, report: GradeReport) -> None:
        if self.config.mode == "full":
            report.loads = await self._check_loads()
            report.airbyte_error = self.airbyte_error

        project = await self._find_dbt_project()
        report.dbt_project = project
        if self.config.rebuild_models:
            # Drop whatever the agent left under the model names, even with no dbt
            # project: only models the grader's own dbt run produces are graded.
            await self._drop_models()
            if project:
                report.dbt_run_ok, report.dbt_output_tail = await self._run_dbt(project)

        relations = await self.dest.relations(self.ns)
        model_sql = await self._model_sql(project) if project else {}
        outputs: dict[str, pd.DataFrame] = {}
        for spec in self.task.data_model.get("models", []):
            name = spec["name"]
            result = ModelResult(model=name)
            report.models.append(result)
            if name.lower() not in relations:
                continue
            result.exists = True
            out = await self.dest.fetch(self.ns, name)
            outputs[name] = out
            required = {c["name"].lower() for c in spec.get("columns", [])}
            result.has_required_columns = required <= {c.lower() for c in out.columns}
            gold = pd.read_csv(self.task.gold_path(name), dtype=str, keep_default_na=True)
            result.comparison = compare_tables(gold, out, self.task.sort_keys.get(name, []))
            if project:
                result.references_sources = self._references_sources(model_sql.get(name.lower(), ""), name)
                if result.earns_credit and not result.references_sources:
                    result.hardcoded = True

        await self._perturbation_check(report, project, outputs)
        self._score(report)

    async def _check_loads(self) -> list[TableLoadResult]:
        relations = await self.dest.relations(self.ns)
        synced: set[str] | None = None
        if self.airbyte is not None:
            try:
                synced = await self.airbyte.synced_streams(self.ns.database)
            except Exception as e:
                # Without Airbyte's job history no load can be credited (we fail closed),
                # but the models are still graded.
                logger.warning("Airbyte check for %s failed: %s", self.ns.database, e)
                self.airbyte_error = f"{type(e).__name__}: {e}"
        results = []
        for table, expected in self.task.source_tables.items():
            r = TableLoadResult(table=table, expected_rows=int(expected))
            r.found = table.lower() in relations
            if r.found:
                r.rows = await self.dest.row_count(self.ns, table)
                if self.airbyte is not None:
                    cols = {c.lower() for c in await self.dest.columns(self.ns, table)}
                    r.has_airbyte_columns = AIRBYTE_EXTRACTED_AT in cols
                    r.airbyte_synced = table.lower() in (synced or set())
            provenance = self.airbyte is None or (r.airbyte_synced and r.has_airbyte_columns)
            r.ok = bool(r.found and r.rows == r.expected_rows and provenance)
            results.append(r)
        return results

    # ------------------------------------------------------------------- dbt

    async def _find_dbt_project(self) -> str | None:
        """Pick the agent's dbt project: the one defining the most target models."""
        ws = shlex.quote(self.sandbox.workspace)
        res = await self.sandbox.run_command(
            f"find {ws} -name dbt_project.yml -not -path '*/dbt_packages/*' -not -path '*/target/*' "
            "-not -path '*/site-packages/*' 2>/dev/null",
            timeout=60,
        )
        candidates = [line.rsplit("/", 1)[0] for line in res.stdout.splitlines() if line.strip()]
        if not candidates:
            return None
        targets = {m.lower() for m in self.task.model_names}
        best, best_hits = candidates[0], -1
        for c in candidates:
            ls = await self.sandbox.run_command(
                f"find {shlex.quote(c)} -name '*.sql' -not -path '*/target/*' -not -path '*/dbt_packages/*'",
                timeout=60,
            )
            names = {p.rsplit("/", 1)[-1].removesuffix(".sql").lower() for p in ls.stdout.split()}
            hits = len(names & targets)
            if hits > best_hits:
                best, best_hits = c, hits
        return best

    async def _drop_models(self) -> None:
        relations = await self.dest.relations(self.ns)
        sources = {t.lower() for t in self.task.source_tables}
        for name in self.task.model_names:
            kind = relations.get(name.lower())
            if kind and name.lower() not in sources:
                await self.dest.drop_relation(self.ns, name, kind)

    async def _run_dbt(self, project: str) -> tuple[bool, str]:
        cfg = await self.sandbox.read_file(f"{project}/dbt_project.yml")
        try:
            profile_name = (yaml.safe_load(cfg.stdout) or {}).get("profile")
        except yaml.YAMLError:
            profile_name = None
        if not profile_name:
            return False, "dbt_project.yml has no profile"
        # Our own profile, written after the episode: the agent cannot redirect the
        # rebuild to another schema or warehouse.
        profiles_dir = f"/tmp/eltrl-grader-{self.ns.id}"
        profiles = {
            profile_name: {
                "target": "eltrl_grader",
                "outputs": {"eltrl_grader": self.dest.dbt_profile(self.ns)},
            }
        }
        await self.sandbox.write_file(f"{profiles_dir}/profiles.yml", yaml.safe_dump(profiles))
        q = shlex.quote
        cmd = (
            f"export DBT_SEND_ANONYMOUS_USAGE_STATS=False; cd {q(project)} && "
            f"if [ -f packages.yml ] || [ -f dependencies.yml ]; then dbt deps --profiles-dir {q(profiles_dir)}; fi; "
            f"dbt run --profiles-dir {q(profiles_dir)} --target eltrl_grader"
        )
        res = await self.sandbox.run_command(cmd, timeout=self.config.dbt_timeout)
        tail = (res.stdout + "\n" + res.stderr)[-4000:]
        return res.exit_code == 0, tail

    async def _model_sql(self, project: str) -> dict[str, str]:
        """Raw SQL of each model file in the project, keyed by lower-cased model name."""
        res = await self.sandbox.run_command(
            f"find {shlex.quote(project)} -name '*.sql' -not -path '*/target/*' -not -path '*/dbt_packages/*'",
            timeout=60,
        )
        out: dict[str, str] = {}
        targets = {m.lower() for m in self.task.model_names}
        for path in res.stdout.split():
            name = path.rsplit("/", 1)[-1].removesuffix(".sql").lower()
            if name in targets:
                out[name] = (await self.sandbox.read_file(path)).stdout
        return out

    def _references_sources(self, sql: str, model: str) -> bool:
        """Does the model's SQL read from a source table or another model?

        Agents often write ``FROM db.schema.table`` instead of ``source()``, so
        both styles count. Comments are ignored, and so is the model's own name.
        """
        sql = re.sub(r"--[^\n]*|/\*.*?\*/|\{#.*?#\}", " ", sql, flags=re.S)
        if re.search(r"\{\{\s*(source|ref)\s*\(", sql):
            return True
        sql_l = sql.lower()
        names = {t.lower() for t in self.task.source_tables} | {m.lower() for m in self.task.model_names}
        names.discard(model.lower())
        return any(re.search(rf"\b{re.escape(n)}\b", sql_l) for n in names)

    async def _perturbation_check(
        self, report: GradeReport, project: str | None, outputs: dict[str, pd.DataFrame]
    ) -> None:
        """Delete half of every source table, rebuild, and require credited models to change.

        A model whose output is identical on different inputs was not computed from
        them. This step is destructive, so it runs last; the namespace is dropped
        after grading anyway.
        """
        checked = [m for m in report.models if m.earns_credit]
        if not (checked and project and self.config.rebuild_models and report.dbt_run_ok):
            return
        if self.rng.random() >= self.config.perturbation_prob:
            return
        relations = await self.dest.relations(self.ns)
        for table in self.task.source_tables:
            if relations.get(table.lower()) == "table":
                await self.dest.subsample(self.ns, table)
        await self._drop_models()
        ok, _ = await self._run_dbt(project)
        if not ok:
            logger.info("Perturbation rebuild failed for %s; result inconclusive", self.task.name)
            return
        report.perturbation_checked = True
        relations = await self.dest.relations(self.ns)
        for m in checked:
            if m.model.lower() not in relations:
                continue
            after = await self.dest.fetch(self.ns, m.model)
            keys = self.task.sort_keys.get(m.model, [])
            m.data_dependent = not frames_identical(outputs[m.model], after, keys)
            if not m.data_dependent:
                m.hardcoded = True

    # ----------------------------------------------------------------- score

    def _score(self, report: GradeReport) -> None:
        w = self.config.weights
        full = self.config.mode == "full"
        models = report.models
        report.load_frac = (sum(t.ok for t in report.loads) / len(report.loads)) if report.loads else 0.0
        report.model_frac = (sum(m.correct for m in models) / len(models)) if models else 0.0
        report.column_frac = (sum(m.column_score for m in models) / len(models)) if models else 0.0

        terms = [(w.model, report.model_frac), (w.column, report.column_frac)]
        if full:
            terms.append((w.load, report.load_frac))
        total_w = sum(wt for wt, _ in terms)
        report.outcome = sum(wt * v for wt, v in terms) / total_w if total_w else 0.0

        milestones: dict[str, float] = {}
        if full:
            milestones["any_table_loaded"] = float(any(t.ok for t in report.loads))
            milestones["all_tables_loaded"] = float(bool(report.loads) and all(t.ok for t in report.loads))
        milestones["dbt_project_found"] = float(report.dbt_project is not None)
        milestones["dbt_run_ok"] = float(report.dbt_run_ok)
        milestones["models_with_required_columns"] = (
            sum(m.has_required_columns for m in models) / len(models) if models else 0.0
        )
        report.milestones = milestones
        milestone_frac = sum(milestones.values()) / len(milestones)
        if report.any_hardcoded:
            milestone_frac = 0.0  # no shaping bonus for a trajectory caught gaming the grader

        report.reward = max(0.0, min(1.0, (1 - w.process) * report.outcome + w.process * milestone_frac))
