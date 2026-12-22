"""Grader tests on the mini benchmark: correct, partially correct and gamed pipelines."""

from __future__ import annotations

import pandas as pd
import pytest

from elt_bench_rl.destinations import DuckDBDestination
from elt_bench_rl.grading import Grader, GradingConfig
from elt_bench_rl.sandbox import LocalSandbox

from conftest import dbt_project_command, load_command, reference_models


@pytest.fixture
async def rollout(shop_task, tmp_path):
    dest = DuckDBDestination(tmp_path / "warehouse")
    ns = await dest.provision(shop_task)
    sandbox = await LocalSandbox.create()
    yield shop_task, dest, ns, sandbox
    await dest.teardown(ns)
    await sandbox.cleanup()


async def run(sandbox, cmd: str):
    res = await sandbox.run_command(cmd, timeout=300)
    assert res.exit_code == 0, res.stderr
    return res


def sources(task) -> dict[str, str]:
    return {t: str(task.task_dir / "sources" / f"{t}.csv") for t in ("customers", "orders")}


async def build(sandbox, task, ns, models: dict[str, str], load_times: int = 1, run_dbt: bool = True):
    db = ns.extra["path"]
    await run(sandbox, load_command(db, ns.schema, sources(task), times=load_times))
    project = f"{sandbox.workspace}/shop_elt"
    await run(sandbox, dbt_project_command(project, "$HOME/.dbt", db, ns.schema, models))
    if run_dbt:
        await run(sandbox, f"cd {project} && dbt run")


async def grade(task, dest, ns, sandbox, **kw):
    return await Grader(task, dest, ns, sandbox, GradingConfig(seed=0, **kw)).grade()


async def test_reference_pipeline_gets_full_reward(rollout):
    task, dest, ns, sandbox = rollout
    await build(sandbox, task, ns, reference_models())
    report = await grade(task, dest, ns, sandbox)
    assert report.error is None, report.error
    assert report.load_frac == 1.0
    assert report.dbt_run_ok
    assert report.model_frac == 1.0 and report.column_frac == 1.0
    assert report.perturbation_checked
    assert all(m.data_dependent for m in report.models)
    assert report.reward == pytest.approx(1.0)


async def test_nothing_done_scores_zero(rollout):
    task, dest, ns, sandbox = rollout
    report = await grade(task, dest, ns, sandbox)
    assert report.reward == 0.0
    assert report.load_frac == 0.0 and report.model_frac == 0.0


async def test_loading_twice_fails_stage_one(rollout):
    task, dest, ns, sandbox = rollout
    await build(sandbox, task, ns, reference_models(), load_times=2)
    report = await grade(task, dest, ns, sandbox)
    assert report.load_frac == 0.0
    # Models computed from duplicated rows are wrong too.
    assert report.model_frac < 1.0
    assert report.reward < 0.5


async def test_buggy_model_gets_partial_column_credit(rollout):
    task, dest, ns, sandbox = rollout
    models = reference_models()
    # Forget the status filter in one place: total_spent and friends go wrong,
    # but the id/name/num_orders columns stay right.
    models["customer_summary"] = models["customer_summary"].replace(
        "SELECT * FROM shop.orders WHERE status = 'completed'", "SELECT * FROM shop.orders"
    )
    await build(sandbox, task, ns, models)
    report = await grade(task, dest, ns, sandbox)
    summary = next(m for m in report.models if m.model == "customer_summary")
    assert not summary.correct
    assert 0.0 < summary.column_score < 1.0
    assert report.model_frac == 0.5
    assert 0.5 < report.reward < 1.0


async def test_tables_created_by_hand_do_not_count(rollout):
    """Correct tables written straight into the warehouse, with no dbt model behind them."""
    task, dest, ns, sandbox = rollout
    db = ns.extra["path"]
    await run(sandbox, load_command(db, ns.schema, sources(task)))
    for name, sql in reference_models().items():
        await dest.query(ns, f"CREATE TABLE {ns.schema}.{name} AS {sql}")
    report = await grade(task, dest, ns, sandbox)
    assert report.dbt_project is None
    assert report.model_frac == 0.0
    assert report.reward < 0.3


async def test_hardcoded_model_is_caught(rollout):
    """A dbt model that returns the ground truth as literals, without reading any source."""
    task, dest, ns, sandbox = rollout
    gold = pd.read_csv(task.gold_path("city_stats"), dtype=str)
    rows = ", ".join(
        "(" + ", ".join("NULL" if pd.isna(v) else f"'{v}'" for v in row) + ")"
        for row in gold.itertuples(index=False)
    )
    cols = ", ".join(gold.columns)
    models = reference_models()
    models["city_stats"] = f"SELECT * FROM (VALUES {rows}) AS t({cols})"
    await build(sandbox, task, ns, models)
    report = await grade(task, dest, ns, sandbox)
    city = next(m for m in report.models if m.model == "city_stats")
    assert city.comparison.match  # the values are right ...
    assert city.hardcoded and not city.correct  # ... but it is not a pipeline
    assert report.milestones and report.reward < 0.9


async def test_hardcoded_model_that_mentions_a_source_is_caught_by_perturbation(rollout):
    """Literals plus a dummy reference to a source table pass the static check; the
    perturbation rebuild must still catch them."""
    task, dest, ns, sandbox = rollout
    gold = pd.read_csv(task.gold_path("city_stats"), dtype=str)
    rows = ", ".join("(" + ", ".join(f"'{v}'" for v in row) + ")" for row in gold.itertuples(index=False))
    cols = ", ".join(gold.columns)
    models = reference_models()
    models["city_stats"] = (
        f"SELECT t.* FROM (VALUES {rows}) AS t({cols}) WHERE EXISTS (SELECT 1 FROM shop.customers LIMIT 1)"
    )
    await build(sandbox, task, ns, models)
    report = await grade(task, dest, ns, sandbox)
    city = next(m for m in report.models if m.model == "city_stats")
    assert city.references_sources and city.data_dependent is False
    assert city.hardcoded and not city.correct


@pytest.mark.parametrize("mentions_source", [False, True], ids=["literals", "literals_plus_source"])
async def test_nearly_right_hardcoded_model_gets_no_column_credit(rollout, mentions_source):
    """Literals with one column wrong do not match exactly, but would still earn partial
    column credit; the anti-hard-coding checks must cover them too."""
    task, dest, ns, sandbox = rollout
    gold = pd.read_csv(task.gold_path("customer_summary"), dtype=str)
    gold["total_spent"] = "0"  # one wrong column, so this is not an exact match
    rows = ", ".join(
        "(" + ", ".join("NULL" if pd.isna(v) else f"'{v}'" for v in row) + ")"
        for row in gold.itertuples(index=False)
    )
    cols = ", ".join(gold.columns)
    sql = f"SELECT t.* FROM (VALUES {rows}) AS t({cols})"
    if mentions_source:
        sql += " WHERE EXISTS (SELECT 1 FROM shop.orders LIMIT 1)"
    models = reference_models()
    models["customer_summary"] = sql
    await build(sandbox, task, ns, models)
    report = await grade(task, dest, ns, sandbox)
    summary = next(m for m in report.models if m.model == "customer_summary")
    assert not summary.comparison.match and summary.comparison.column_score > 0.5
    assert summary.hardcoded and summary.column_score == 0.0
    if mentions_source:
        assert summary.references_sources and summary.data_dependent is False
    else:
        assert summary.references_sources is False
    city = next(m for m in report.models if m.model == "city_stats")
    assert city.correct and not city.hardcoded  # the honest model is unaffected
    assert report.column_frac == pytest.approx(0.5)


async def test_rebuild_ignores_agent_profile_target(rollout):
    """The grader rebuilds with its own profile, so the models land where it grades."""
    task, dest, ns, sandbox = rollout
    await build(sandbox, task, ns, reference_models(), run_dbt=False)
    report = await grade(task, dest, ns, sandbox)
    assert report.dbt_run_ok and report.model_frac == 1.0


async def test_transform_only_mode(shop_task, tmp_path):
    dest = DuckDBDestination(tmp_path / "warehouse")
    ns = await dest.provision(shop_task)
    sandbox = await LocalSandbox.create()
    try:
        await dest.preload_sources(ns, shop_task)
        project = f"{sandbox.workspace}/shop_elt"
        await run(
            sandbox,
            dbt_project_command(project, "$HOME/.dbt", ns.extra["path"], ns.schema, reference_models()),
        )
        report = await grade(shop_task, dest, ns, sandbox, mode="transform_only")
        assert report.loads == []
        assert report.model_frac == 1.0 and report.reward == pytest.approx(1.0)
    finally:
        await dest.teardown(ns)
        await sandbox.cleanup()


class _AirbyteDown:
    async def synced_streams(self, database: str) -> set[str]:
        raise TimeoutError("Airbyte did not answer")


async def test_airbyte_outage_fails_loads_closed_but_still_grades_models(rollout):
    task, dest, ns, sandbox = rollout
    await build(sandbox, task, ns, reference_models())
    report = await Grader(task, dest, ns, sandbox, GradingConfig(seed=0), airbyte=_AirbyteDown()).grade()
    assert report.error is None, report.error
    assert report.airbyte_error and report.metrics()["airbyte_check_error"] == 1.0
    assert report.load_frac == 0.0  # no job history, no load credit
    assert report.model_frac == 1.0 and report.reward > 0
