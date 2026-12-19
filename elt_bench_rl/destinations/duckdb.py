"""DuckDB destination: a credential-free local warehouse.

Each rollout gets its own database file, so rollouts never share state and
teardown is deleting a file. There is no Airbyte here: the task's sources are
local files and the agent loads them itself (``loader = "local"``). This
destination exists for development and the credential-free integration test;
the official benchmark tasks run on Snowflake.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from elt_bench_rl.destinations.base import Destination, Namespace, check_identifier

if TYPE_CHECKING:
    from elt_bench_rl.tasks import ELTTask


class DuckDBDestination(Destination):
    name = "duckdb"
    display_name = "DuckDB"
    loader = "local"
    dbt_adapter = "duckdb"

    def __init__(self, root_dir: str | Path | None = None):
        self.root_dir = Path(root_dir or tempfile.mkdtemp(prefix="eltrl-duckdb-")).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ns: Namespace) -> Path:
        return Path(ns.extra["path"])

    def _provision(self, task: ELTTask, namespace_id: str) -> Namespace:
        import duckdb

        path = self.root_dir / f"{namespace_id}.duckdb"
        schema = check_identifier(task.name)
        with duckdb.connect(str(path)) as con:
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        return Namespace(
            id=namespace_id,
            task=task.name,
            database=path.stem,
            schema=schema,
            agent_config={"path": str(path), "schema": schema},
            extra={"path": str(path)},
        )

    def _teardown(self, ns: Namespace) -> None:
        path = self._path(ns)
        for p in (path, path.with_suffix(".duckdb.wal")):
            p.unlink(missing_ok=True)

    def _query(self, ns: Namespace, sql: str, *, as_agent: bool) -> pd.DataFrame:
        import duckdb

        # A short-lived connection per statement: the agent's dbt runs open the
        # same file from another process, and DuckDB allows one writer at a time.
        with duckdb.connect(str(self._path(ns))) as con:
            rel = con.sql(sql)
            if rel is None:
                return pd.DataFrame()
            return rel.df()

    def qualified(self, ns: Namespace, table: str) -> str:
        return f"{ns.schema}.{check_identifier(table)}"

    def _relations_sql(self, ns: Namespace) -> str:
        return (
            "SELECT table_name, table_type FROM information_schema.tables "
            f"WHERE lower(table_schema) = lower('{ns.schema}')"
        )

    def _subsample_sql(self, ns: Namespace, table: str) -> str:
        return f"DELETE FROM {self.qualified(ns, table)} WHERE rowid % 2 = 0"

    def fill_config(self, config: dict[str, Any], ns: Namespace) -> dict[str, Any]:
        config = dict(config)
        config["duckdb"] = {"config": dict(ns.agent_config)}
        return config

    def dbt_profile(self, ns: Namespace) -> dict[str, Any]:
        return {"type": "duckdb", "path": str(self._path(ns)), "schema": ns.schema, "threads": 1}

    async def preload_sources(self, ns: Namespace, task: ELTTask) -> None:
        for spec in task.config.get("flat_files", []):
            table = check_identifier(spec["table"])
            src = (task.task_dir / spec["path"]).resolve()
            src_sql = str(src).replace("'", "''")
            await self.query(
                ns,
                f"CREATE OR REPLACE TABLE {self.qualified(ns, table)} AS "
                f"SELECT * FROM read_csv_auto('{src_sql}', header=true)",
            )

    def prompt_notes(self, ns: Namespace) -> str:
        return (
            f"The warehouse is the DuckDB database file {ns.extra['path']}. Load every source "
            f"table listed in config.yaml into the schema `{ns.schema}` of that file, keeping "
            "the table names from config.yaml, then build the data models in the same schema "
            "with a dbt project (adapter: dbt-duckdb)."
        )
