"""The agent's tools: a shell, an SQL client and a submit action."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from tinker_cookbook.tool_use import ToolResult, simple_tool_result, tool

from elt_bench_rl.destinations.base import Destination, Namespace
from elt_bench_rl.sandbox import WorkspaceSandbox

logger = logging.getLogger(__name__)


class ELTTools:
    """Tools bound to one rollout's sandbox and warehouse namespace."""

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        destination: Destination,
        namespace: Namespace,
        command_timeout: int = 600,
        max_output_chars: int = 12000,
        max_sql_rows: int = 50,
    ):
        self.sandbox = sandbox
        self.destination = destination
        self.namespace = namespace
        self.command_timeout = command_timeout
        self.max_output_chars = max_output_chars
        self.max_sql_rows = max_sql_rows
        self.calls: dict[str, int] = {"bash": 0, "sql": 0, "submit": 0}

    def _clip(self, text: str) -> str:
        # Keep the end of long outputs: errors (dbt, terraform) are printed last.
        n = self.max_output_chars
        if len(text) <= n:
            return text
        head = n // 4
        return f"{text[:head]}\n... [{len(text) - n} characters omitted] ...\n{text[-(n - head) :]}"

    @tool
    async def bash(
        self, command: Annotated[str, "Shell command to run in the project workspace."]
    ) -> ToolResult:
        """Run a bash command in the project workspace and return its exit code and output."""
        self.calls["bash"] += 1
        result = await self.sandbox.run_command(
            command, workdir=self.sandbox.workspace, timeout=self.command_timeout
        )
        payload = {
            "exit_code": result.exit_code,
            "stdout": self._clip(result.stdout),
            "stderr": self._clip(result.stderr),
        }
        return simple_tool_result(json.dumps(payload))

    @tool
    async def sql(
        self, query: Annotated[str, "One SQL statement to run on the data warehouse."]
    ) -> ToolResult:
        """Run one SQL statement on the data warehouse and return up to 50 result rows."""
        self.calls["sql"] += 1
        try:
            df = await self.destination.query(self.namespace, query, as_agent=True)
        except Exception as e:
            return simple_tool_result(json.dumps({"error": self._clip(f"{type(e).__name__}: {e}")}))
        if df.empty and not len(df.columns):
            return simple_tool_result(json.dumps({"status": "ok"}))
        shown = df.head(self.max_sql_rows)
        text = shown.to_csv(index=False)
        if len(df) > self.max_sql_rows:
            text += f"... ({len(df)} rows in total, showing the first {self.max_sql_rows})\n"
        return simple_tool_result(self._clip(text))

    @tool
    async def submit(
        self, summary: Annotated[str, "A short description of the pipeline you built."] = ""
    ) -> ToolResult:
        """Finish the task. The warehouse is graded after this call."""
        self.calls["submit"] += 1
        return simple_tool_result("Submitted. The pipeline will now be graded.", should_stop=True)

    @property
    def all(self):
        return [self.bash, self.sql, self.submit]
