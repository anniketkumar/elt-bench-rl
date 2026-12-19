from __future__ import annotations

import shlex
import textwrap
from pathlib import Path

import pytest

from elt_bench_rl.tasks import ELTTask, load_tasks

MINI_BENCH = Path(__file__).parent / "fixtures" / "mini_bench"
REFERENCE = MINI_BENCH / "reference_solution" / "shop"


@pytest.fixture
def shop_task() -> ELTTask:
    tasks = load_tasks(MINI_BENCH, "duckdb", MINI_BENCH / "ground_truth")
    assert [t.name for t in tasks] == ["shop"]
    return tasks[0]


def load_command(db_path: str, schema: str, tables: dict[str, str], times: int = 1) -> str:
    """Shell command that loads CSV files into DuckDB (``times`` > 1 duplicates rows)."""
    stmts = [f"CREATE SCHEMA IF NOT EXISTS {schema}"]
    for table, path in tables.items():
        stmts.append(
            f"CREATE OR REPLACE TABLE {schema}.{table} AS SELECT * FROM read_csv_auto('{path}', header=true)"
        )
        for _ in range(times - 1):
            stmts.append(f"INSERT INTO {schema}.{table} SELECT * FROM read_csv_auto('{path}', header=true)")
    code = f"import duckdb\ncon = duckdb.connect({db_path!r})\n"
    code += "".join(f"con.execute({s!r})\n" for s in stmts)
    code += "con.close()\n"
    return f"python -c {shlex.quote(code)}"


def dbt_project_command(
    project: str, profile_dir: str, db_path: str, schema: str, models: dict[str, str]
) -> str:
    """Shell command that writes a dbt-duckdb project and its profile."""
    files = {
        f"{project}/dbt_project.yml": textwrap.dedent(
            """\
            name: shop_elt
            version: "1.0.0"
            config-version: 2
            profile: shop_elt
            model-paths: ["models"]
            """
        ),
        f"{profile_dir}/profiles.yml": textwrap.dedent(
            f"""\
            shop_elt:
              target: dev
              outputs:
                dev:
                  type: duckdb
                  path: {db_path}
                  schema: {schema}
                  threads: 1
            """
        ),
    }
    for name, sql in models.items():
        files[f"{project}/models/{name}.sql"] = sql
    parts = []
    for path, content in files.items():
        # Double quotes so that $HOME expands; the paths have no other specials.
        parts.append(f'mkdir -p "{Path(path).parent}"')
        parts.append(f"cat > \"{path}\" <<'EOF_ELTRL'\n{content}\nEOF_ELTRL")
    return "\n".join(parts)


def reference_models() -> dict[str, str]:
    return {p.stem: p.read_text() for p in REFERENCE.glob("*.sql")}
