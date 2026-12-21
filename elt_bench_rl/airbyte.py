"""Check, from Airbyte itself, which streams were really synced into a namespace.

The agent can write anything into the warehouse with its credentials, so a
correct row count alone does not prove the table came through Airbyte. Here
we ask the Airbyte API (with the grader's own credentials) which connections
write into the rollout's database, and which of their streams have a
succeeded sync job. We never read the agent's terraform state for this: it is
a file the agent controls.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AirbyteSettings:
    api_url: str  # e.g. http://localhost:8000/api/public/v1
    username: str
    password: str
    workspace_id: str
    # Airbyte's API can take minutes to answer while syncs are running on a small machine.
    timeout: float = 120.0
    attempts: int = 3


class AirbyteVerifier:
    def __init__(self, settings: AirbyteSettings):
        self.s = settings

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.s.api_url.rstrip('/')}/{path.lstrip('/')}"
        for attempt in range(1, self.s.attempts + 1):
            try:
                r = requests.get(
                    url,
                    params=params,
                    auth=(self.s.username, self.s.password),
                    headers={"accept": "application/json"},
                    timeout=self.s.timeout,
                )
                if r.status_code < 500 or attempt == self.s.attempts:
                    r.raise_for_status()
                    return r.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.s.attempts:
                    raise
            logger.warning("Airbyte %s: attempt %d of %d failed, retrying", path, attempt, self.s.attempts)
            time.sleep(5 * attempt)
        raise AssertionError("unreachable")

    def _list(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        offset, limit = 0, 100
        while True:
            page = self._get(path, {**params, "limit": limit, "offset": offset})
            data = page.get("data", [])
            out.extend(data)
            if len(data) < limit:
                return out
            offset += limit

    def _synced_streams(self, database: str) -> set[str]:
        ws = {"workspaceIds": self.s.workspace_id}
        destinations = {
            d["destinationId"]
            for d in self._list("destinations", ws)
            if str((d.get("configuration") or {}).get("database", "")).upper() == database.upper()
        }
        if not destinations:
            return set()

        streams: set[str] = set()
        for conn in self._list("connections", ws):
            if conn.get("destinationId") not in destinations:
                continue
            jobs = self._list("jobs", {"connectionId": conn["connectionId"], "jobType": "sync"})
            if not any(j.get("status") == "succeeded" for j in jobs):
                continue
            for stream in (conn.get("configurations") or {}).get("streams", []):
                if stream.get("name"):
                    streams.add(str(stream["name"]).lower())
        return streams

    async def synced_streams(self, database: str) -> set[str]:
        """Lower-cased names of streams with a succeeded sync into ``database``."""
        return await asyncio.to_thread(self._synced_streams, database)

    def _delete_for_database(self, database: str) -> None:
        """Remove the connections, sources and destination a rollout created."""
        ws = {"workspaceIds": self.s.workspace_id}
        dest_ids = {
            d["destinationId"]
            for d in self._list("destinations", ws)
            if str((d.get("configuration") or {}).get("database", "")).upper() == database.upper()
        }
        if not dest_ids:
            return
        source_ids: set[str] = set()
        base = self.s.api_url.rstrip("/")
        auth = (self.s.username, self.s.password)
        for conn in self._list("connections", ws):
            if conn.get("destinationId") in dest_ids:
                source_ids.add(conn["sourceId"])
                requests.delete(
                    f"{base}/connections/{conn['connectionId']}", auth=auth, timeout=self.s.timeout
                )
        for sid in source_ids:
            requests.delete(f"{base}/sources/{sid}", auth=auth, timeout=self.s.timeout)
        for did in dest_ids:
            requests.delete(f"{base}/destinations/{did}", auth=auth, timeout=self.s.timeout)

    async def delete_for_database(self, database: str) -> None:
        try:
            await asyncio.to_thread(self._delete_for_database, database)
        except Exception as e:
            logger.warning("Airbyte cleanup for %s failed: %s", database, e)
