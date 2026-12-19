"""Snowflake destination, the warehouse used by the official ELT-Bench tasks.

Per rollout we create a database, a role that owns it, and a user with that
role. The agent (and the Airbyte destination it configures) only gets the
user's credentials, so it cannot read the ground truth, the admin's objects or
another rollout's database. Teardown drops all three.

Admin credentials are read from a JSON file in the format ELT-Bench uses for
``setup/destination/snowflake_credential.json``::

    {"account": "...", "user": "...", "password": "...",
     "role": "ACCOUNTADMIN", "warehouse": "COMPUTE_WH"}

The admin role needs CREATE DATABASE, CREATE ROLE and CREATE USER.
"""

from __future__ import annotations

import json
import secrets
import string
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from elt_bench_rl.destinations.base import Destination, Namespace, check_identifier

if TYPE_CHECKING:
    from elt_bench_rl.tasks import ELTTask


def _password(n: int = 24) -> str:
    alphabet = string.ascii_letters + string.digits
    # Snowflake's default password policy wants upper, lower and digits.
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(n))
        if any(c.isupper() for c in pw) and any(c.islower() for c in pw) and any(c.isdigit() for c in pw):
            return pw


class SnowflakeDestination(Destination):
    name = "snowflake"
    display_name = "Snowflake"
    loader = "airbyte"
    dbt_adapter = "snowflake"

    def __init__(
        self,
        credential_path: str | Path,
        source_database: str | None = None,
        scoped_users: bool = True,
    ):
        """
        Args:
            credential_path: admin credential JSON (see module docstring).
            source_database: database holding one schema per task with correctly
                loaded source tables; required only for transform-only mode.
            scoped_users: create a per-rollout role and user. Turn off only on
                accounts where the admin cannot create users; the agent then
                gets the admin credentials and isolation relies on naming.
        """
        self.credentials: dict[str, Any] = json.loads(Path(credential_path).expanduser().read_text())
        for key in ("account", "user", "password", "warehouse"):
            if key not in self.credentials:
                raise ValueError(f"{credential_path} is missing {key!r}")
        self.warehouse = check_identifier(self.credentials["warehouse"].upper())
        self.admin_role = check_identifier(self.credentials.get("role", "ACCOUNTADMIN").upper())
        self.source_database = check_identifier(source_database.upper()) if source_database else None
        self.scoped_users = scoped_users

    # -- connections -------------------------------------------------------------

    def _connect(self, ns: Namespace | None, as_agent: bool):
        import snowflake.connector

        if as_agent and ns is not None and self.scoped_users:
            return snowflake.connector.connect(
                account=self.credentials["account"],
                user=ns.extra["user"],
                password=ns.extra["password"],
                role=ns.extra["role"],
                warehouse=self.warehouse,
                database=ns.database,
                schema=ns.schema,
            )
        return snowflake.connector.connect(
            account=self.credentials["account"],
            user=self.credentials["user"],
            password=self.credentials["password"],
            role=self.admin_role,
            warehouse=self.warehouse,
        )

    def _execute_all(self, statements: list[str]) -> None:
        with self._connect(None, as_agent=False) as con, con.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)

    def _query(self, ns: Namespace, sql: str, *, as_agent: bool) -> pd.DataFrame:
        with self._connect(ns, as_agent) as con, con.cursor() as cur:
            cur.execute(sql)
            if cur.description is None:
                return pd.DataFrame()
            cols = [d[0] for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)

    # -- lifecycle -----------------------------------------------------------------

    def _provision(self, task: ELTTask, namespace_id: str) -> Namespace:
        db = check_identifier(namespace_id.upper())
        schema = check_identifier(task.name.upper())
        role, user, password = f"{db}_ROLE", f"{db}_USER", _password()
        stmts = [f"CREATE DATABASE {db}", f"CREATE SCHEMA {db}.{schema}"]
        if self.scoped_users:
            stmts += [
                f"CREATE ROLE {role}",
                # The admin inherits the rollout role, so grading can read everything.
                f"GRANT ROLE {role} TO ROLE {self.admin_role}",
                f"GRANT USAGE ON WAREHOUSE {self.warehouse} TO ROLE {role}",
                f"GRANT OWNERSHIP ON SCHEMA {db}.{schema} TO ROLE {role} COPY CURRENT GRANTS",
                f"GRANT OWNERSHIP ON DATABASE {db} TO ROLE {role} COPY CURRENT GRANTS",
                f"CREATE USER {user} PASSWORD = '{password}' TYPE = LEGACY_SERVICE "
                f"DEFAULT_ROLE = {role} DEFAULT_WAREHOUSE = {self.warehouse} "
                f"DEFAULT_NAMESPACE = {db}.{schema} MUST_CHANGE_PASSWORD = FALSE",
                f"GRANT ROLE {role} TO USER {user}",
            ]
        else:
            role, user, password = self.admin_role, self.credentials["user"], self.credentials["password"]

        try:
            self._execute_all(stmts)
        except Exception:
            # Leave nothing behind if any step failed.
            self._teardown_names(db, role if self.scoped_users else None, user if self.scoped_users else None)
            raise

        return Namespace(
            id=namespace_id,
            task=task.name,
            database=db,
            schema=schema,
            agent_config={
                "account": self.credentials["account"],
                "database": db,
                "schema": schema,
                "username": user,
                "password": password,
                "role": role,
                "warehouse": self.warehouse,
            },
            extra={"user": user, "password": password, "role": role},
        )

    def _teardown_names(self, db: str, role: str | None, user: str | None) -> None:
        stmts = [f"DROP DATABASE IF EXISTS {db}"]
        if user:
            stmts.append(f"DROP USER IF EXISTS {user}")
        if role:
            stmts.append(f"DROP ROLE IF EXISTS {role}")
        self._execute_all(stmts)

    def _teardown(self, ns: Namespace) -> None:
        if self.scoped_users:
            self._teardown_names(ns.database, ns.extra["role"], ns.extra["user"])
        else:
            self._teardown_names(ns.database, None, None)

    # -- SQL pieces ------------------------------------------------------------------

    def qualified(self, ns: Namespace, table: str) -> str:
        # Unquoted on purpose: Airbyte, dbt and the benchmark evaluator all use
        # unquoted identifiers, which Snowflake resolves case-insensitively.
        return f"{ns.database}.{ns.schema}.{check_identifier(table)}"

    def _relations_sql(self, ns: Namespace) -> str:
        return (
            f"SELECT table_name, table_type FROM {ns.database}.information_schema.tables "
            f"WHERE table_schema = '{ns.schema}'"
        )

    def _subsample_sql(self, ns: Namespace, table: str) -> str:
        return f"DELETE FROM {self.qualified(ns, table)} WHERE MOD(ABS(HASH(*)), 2) = 0"

    def fill_config(self, config: dict[str, Any], ns: Namespace) -> dict[str, Any]:
        config = dict(config)
        block = dict(config.get("snowflake", {}).get("config", {}))
        block.update(ns.agent_config)
        config["snowflake"] = {"config": block}
        return config

    def dbt_profile(self, ns: Namespace) -> dict[str, Any]:
        return {
            "type": "snowflake",
            "account": self.credentials["account"],
            "user": ns.extra["user"],
            "password": ns.extra["password"],
            "role": ns.extra["role"],
            "warehouse": self.warehouse,
            "database": ns.database,
            "schema": ns.schema,
            "threads": 4,
        }

    async def preload_sources(self, ns: Namespace, task: ELTTask) -> None:
        if not self.source_database:
            raise ValueError("Transform-only mode on Snowflake needs source_database")
        src = f"{self.source_database}.{check_identifier(task.name.upper())}"
        stmts = [
            # Zero-copy clone: instant, and the source tables keep their Airbyte columns.
            f"CREATE OR REPLACE SCHEMA {ns.database}.{ns.schema} CLONE {src}",
        ]
        if self.scoped_users:
            role = ns.extra["role"]
            stmts += [
                f"GRANT OWNERSHIP ON SCHEMA {ns.database}.{ns.schema} TO ROLE {role} COPY CURRENT GRANTS",
                f"GRANT OWNERSHIP ON ALL TABLES IN SCHEMA {ns.database}.{ns.schema} TO ROLE {role} "
                "COPY CURRENT GRANTS",
            ]
        await self._run_async(stmts)

    async def _run_async(self, stmts: list[str]) -> None:
        import asyncio

        await asyncio.to_thread(self._execute_all, stmts)

    def prompt_notes(self, ns: Namespace) -> str:
        return (
            f"Load the source tables into Snowflake database {ns.database}, schema {ns.schema} "
            "(the snowflake block of config.yaml already points there), and build the data "
            "models in the same schema."
        )
