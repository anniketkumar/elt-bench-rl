"""Loading ELT-Bench tasks from a checkout of the benchmark.

Expected layout (this is the layout of uiuc-kang-lab/ELT-Bench):

    <bench_root>/
      elt-bench/<destination>/<task>/config.yaml       connection info
      elt-bench/<destination>/<task>/data_model.yaml   target data models
      elt-bench/schemas/<task>/*.csv                   source table descriptions
      documentation/*.md                               Airbyte / warehouse docs
      setup/main.tf, setup/check_job_status.py         Airbyte project skeleton
      evaluation/table.json                            expected source row counts
      evaluation/sort_key.json                         unique key of every model

Ground truth lives outside the checkout (it is downloaded from Hugging Face):

    <gt_root>/<task>/<model>.csv
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ELTTask:
    name: str
    bench_root: Path
    destination: str
    gt_dir: Path
    source_tables: dict[str, int] = field(default_factory=dict)
    sort_keys: dict[str, list[str]] = field(default_factory=dict)

    @property
    def task_dir(self) -> Path:
        return self.bench_root / "elt-bench" / self.destination / self.name

    @property
    def schema_dir(self) -> Path:
        return self.bench_root / "elt-bench" / "schemas" / self.name

    @property
    def config(self) -> dict:
        return yaml.safe_load((self.task_dir / "config.yaml").read_text())

    @cached_property
    def data_model(self) -> dict:
        return yaml.safe_load((self.task_dir / "data_model.yaml").read_text())

    @property
    def model_names(self) -> list[str]:
        return [m["name"] for m in self.data_model.get("models", [])]

    def gold_path(self, model: str) -> Path:
        return self.gt_dir / f"{model}.csv"

    def to_dict(self) -> dict[str, str]:
        # Keeps logged run configs small: the task files stay on disk.
        return {"name": self.name, "destination": self.destination, "bench_root": str(self.bench_root)}

    def __hash__(self) -> int:
        return hash((self.name, self.destination, str(self.bench_root)))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def load_tasks(
    bench_root: str | Path,
    destination: str,
    gt_root: str | Path,
    only: list[str] | None = None,
) -> list[ELTTask]:
    """Load every task that has a project base, row counts and ground truth.

    Tasks missing any of these are skipped with a warning rather than failing,
    because the published ground truth does not always cover every task.
    """
    bench_root = Path(bench_root).expanduser().resolve()
    gt_root = Path(gt_root).expanduser().resolve()
    task_root = bench_root / "elt-bench" / destination
    if not task_root.is_dir():
        raise FileNotFoundError(f"No tasks for destination {destination!r} under {task_root}")

    table_counts = _read_json(bench_root / "evaluation" / "table.json")
    sort_keys = _read_json(bench_root / "evaluation" / "sort_key.json")
    wanted = set(only) if only else None

    tasks: list[ELTTask] = []
    for task_dir in sorted(p for p in task_root.iterdir() if p.is_dir()):
        name = task_dir.name
        if wanted is not None and name not in wanted:
            continue
        if not (task_dir / "config.yaml").exists() or not (task_dir / "data_model.yaml").exists():
            logger.warning("Skipping %s: missing config.yaml or data_model.yaml", name)
            continue
        if name not in table_counts:
            logger.warning("Skipping %s: no expected row counts in table.json", name)
            continue
        task = ELTTask(
            name=name,
            bench_root=bench_root,
            destination=destination,
            gt_dir=gt_root / name,
            source_tables=dict(table_counts[name]),
            sort_keys={k: list(v) for k, v in sort_keys.get(name, {}).items()},
        )
        missing = [m for m in task.model_names if not task.gold_path(m).exists()]
        if missing:
            logger.warning("Skipping %s: no ground truth for %s", name, missing)
            continue
        tasks.append(task)

    if wanted is not None and len(tasks) != len(wanted):
        found = {t.name for t in tasks}
        logger.warning("Requested tasks not loaded: %s", sorted(wanted - found))
    return tasks


def split_tasks(tasks: list[ELTTask], num_eval: int, seed: int = 0) -> tuple[list[ELTTask], list[ELTTask]]:
    """Hold out ``num_eval`` tasks with a fixed seed so every run evaluates on the same ones."""
    if num_eval <= 0:
        return list(tasks), []
    if num_eval >= len(tasks):
        raise ValueError(f"num_eval={num_eval} leaves no training tasks out of {len(tasks)}")
    held_out = set(random.Random(seed).sample(range(len(tasks)), num_eval))
    train = [t for i, t in enumerate(tasks) if i not in held_out]
    evals = [t for i, t in enumerate(tasks) if i in held_out]
    return train, evals
