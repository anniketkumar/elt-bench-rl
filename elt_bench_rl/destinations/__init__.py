"""Warehouse backends.

To add a warehouse, subclass :class:`Destination` and register it in
``DESTINATIONS`` below.
"""

from __future__ import annotations

from typing import Any

from elt_bench_rl.destinations.base import Destination, Namespace, check_identifier
from elt_bench_rl.destinations.duckdb import DuckDBDestination
from elt_bench_rl.destinations.snowflake import SnowflakeDestination

DESTINATIONS: dict[str, type[Destination]] = {
    DuckDBDestination.name: DuckDBDestination,
    SnowflakeDestination.name: SnowflakeDestination,
}


def make_destination(name: str, **kwargs: Any) -> Destination:
    try:
        cls = DESTINATIONS[name]
    except KeyError:
        raise ValueError(f"Unknown destination {name!r}; choose from {sorted(DESTINATIONS)}") from None
    return cls(**kwargs)


__all__ = [
    "DESTINATIONS",
    "Destination",
    "DuckDBDestination",
    "Namespace",
    "SnowflakeDestination",
    "check_identifier",
    "make_destination",
]
