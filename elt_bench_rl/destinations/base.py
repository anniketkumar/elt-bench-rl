"""Warehouse abstraction.

Everything the environment and grader need from a data warehouse goes
through :class:`Destination`. Supporting a new warehouse means writing one
subclass; the environment, tools and grader do not change.

Each rollout gets its own :class:`Namespace`: an isolated place in the
warehouse (a database, schema or file) plus, where the warehouse supports it,
credentials that can only touch that place. The agent only ever sees the
namespace's credentials; the grader uses the destination's admin connection.
"""

from __future__ import annotations

import abc
import asyncio
import re
import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import pandas as pd

if TYPE_CHECKING:
    from elt_bench_rl.tasks import ELTTask

LoaderKind = Literal["airbyte", "local"]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


def check_identifier(name: str) -> str:
    """Reject anything that is not a plain SQL identifier.

    Table names reach us from task files and from the warehouse catalog; we
    interpolate them into SQL, so refuse anything unusual instead of quoting.
    """
    if not _IDENT.match(name):
        raise ValueError(f"Refusing to use {name!r} as an SQL identifier")
    return name


def new_namespace_id(prefix: str = "eltrl") -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


@dataclass
class Namespace:
    """One rollout's private area in the warehouse."""

    id: str
    task: str
    database: str
    schema: str
    # Values written into the destination block of the agent's config.yaml.
    agent_config: dict[str, Any] = field(default_factory=dict)
    # Anything else the destination needs later (scoped user, file paths, ...).
    extra: dict[str, Any] = field(default_factory=dict)


class Destination(abc.ABC):
    """A data warehouse the environment can load into and grade against."""

    name: ClassVar[str]
    display_name: ClassVar[str]
    loader: ClassVar[LoaderKind]
    dbt_adapter: ClassVar[str]

    # -- lifecycle -----------------------------------------------------------

    @abc.abstractmethod
    def _provision(self, task: ELTTask, namespace_id: str) -> Namespace: ...

    @abc.abstractmethod
    def _teardown(self, ns: Namespace) -> None: ...

    async def provision(self, task: ELTTask, namespace_id: str | None = None) -> Namespace:
        return await asyncio.to_thread(self._provision, task, namespace_id or new_namespace_id())

    async def teardown(self, ns: Namespace) -> None:
        await asyncio.to_thread(self._teardown, ns)

    # -- queries ---------------------------------------------------------------

    @abc.abstractmethod
    def _query(self, ns: Namespace, sql: str, *, as_agent: bool) -> pd.DataFrame:
        """Run one statement. ``as_agent`` uses the namespace's own credentials."""

    async def query(self, ns: Namespace, sql: str, *, as_agent: bool = False) -> pd.DataFrame:
        return await asyncio.to_thread(self._query, ns, sql, as_agent=as_agent)

    @abc.abstractmethod
    def qualified(self, ns: Namespace, table: str) -> str:
        """Fully qualified name of a table in the namespace's task schema."""

    @abc.abstractmethod
    def _relations_sql(self, ns: Namespace) -> str:
        """Query returning (name, kind) of every table and view in the task schema."""

    async def relations(self, ns: Namespace) -> dict[str, str]:
        """Map lower-cased relation name -> kind ('table' or 'view')."""
        df = await self.query(ns, self._relations_sql(ns))
        out: dict[str, str] = {}
        for name, kind in df.itertuples(index=False, name=None):
            out[str(name).lower()] = "view" if "VIEW" in str(kind).upper() else "table"
        return out

    async def row_count(self, ns: Namespace, table: str) -> int:
        df = await self.query(ns, f"SELECT COUNT(*) AS n FROM {self.qualified(ns, table)}")
        return int(df.iloc[0, 0])

    async def columns(self, ns: Namespace, table: str) -> list[str]:
        df = await self.query(ns, f"SELECT * FROM {self.qualified(ns, table)} LIMIT 0")
        return [str(c) for c in df.columns]

    async def fetch(self, ns: Namespace, table: str) -> pd.DataFrame:
        return await self.query(ns, f"SELECT * FROM {self.qualified(ns, table)}")

    async def drop_relation(self, ns: Namespace, table: str, kind: str) -> None:
        keyword = "VIEW" if kind == "view" else "TABLE"
        await self.query(ns, f"DROP {keyword} IF EXISTS {self.qualified(ns, table)}")

    @abc.abstractmethod
    def _subsample_sql(self, ns: Namespace, table: str) -> str:
        """Statement that deletes roughly half the rows of a table, deterministically."""

    async def subsample(self, ns: Namespace, table: str) -> None:
        await self.query(ns, self._subsample_sql(ns, table))

    # -- task setup ------------------------------------------------------------

    @abc.abstractmethod
    def fill_config(self, config: dict[str, Any], ns: Namespace) -> dict[str, Any]:
        """Point the task's config.yaml at this namespace. Returns the new config."""

    @abc.abstractmethod
    def dbt_profile(self, ns: Namespace) -> dict[str, Any]:
        """A dbt ``outputs`` entry that writes into the namespace's task schema."""

    async def preload_sources(self, ns: Namespace, task: ELTTask) -> None:
        """Put correctly loaded source tables in place (transform-only mode)."""
        raise NotImplementedError(f"{self.display_name} does not support transform-only mode")

    def prompt_notes(self, ns: Namespace) -> str:
        """Destination-specific hints appended to the task instruction."""
        return ""
