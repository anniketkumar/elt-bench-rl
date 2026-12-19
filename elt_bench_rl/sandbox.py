"""Execution sandboxes for the agent's shell.

Both classes follow ``tinker_cookbook.sandbox.SandboxInterface`` and add
``upload_dir`` (copy the project base in) and ``workspace`` (where it lives).

* :class:`DockerSandbox` runs one container per rollout, attached to the
  networks of the ELT-Bench sources and Airbyte. Used for real tasks.
* :class:`LocalSandbox` runs commands as host subprocesses inside a private
  temp directory. It is **not** an isolation boundary; it exists so the
  integration test and local debugging need nothing but Python.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import shutil
import signal
import tempfile
import uuid
from pathlib import Path
from typing import Protocol

from tinker_cookbook.sandbox import SandboxInterface, SandboxResult

logger = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT = 128 * 1024
TIMEOUT_EXIT_CODE = 124

# Hosts that serve the ELT-Bench ground truth. Docker sandboxes map them to dead
# addresses (IPv4 and IPv6) in /etc/hosts so the answers cannot be downloaded by
# accident. The agent runs as root and could undo this, so it is a guard rail,
# not a firewall; for strict egress control run the sandbox on a network that only
# reaches the sources, Airbyte and the warehouse. GitHub stays reachable:
# `terraform init` fetches the Airbyte provider from GitHub releases.
GROUND_TRUTH_HOSTS = (
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
)


class WorkspaceSandbox(SandboxInterface, Protocol):
    @property
    def workspace(self) -> str: ...

    async def upload_dir(self, local_dir: Path, remote_dir: str) -> None: ...


def _truncate(data: bytes, limit: int | None) -> str:
    limit = limit or DEFAULT_MAX_OUTPUT
    text = data.decode("utf-8", errors="replace")
    if len(text) > limit:
        return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"
    return text


async def _communicate(proc: asyncio.subprocess.Process, timeout: float, stdin: bytes | None = None):
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
        return out, err, proc.returncode, False
    except TimeoutError:
        return b"", b"", TIMEOUT_EXIT_CODE, True


class LocalSandbox:
    """Host subprocesses in a private directory. For tests and development only."""

    def __init__(self, root: Path | None = None):
        self._root = Path(root or tempfile.mkdtemp(prefix="eltrl-sbx-")).resolve()
        self._workspace = self._root / "workspace"
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._home = self._root / "home"
        self._home.mkdir(exist_ok=True)
        self._id = f"local-{uuid.uuid4().hex[:8]}"

    @classmethod
    async def create(cls) -> LocalSandbox:
        return cls()

    @property
    def sandbox_id(self) -> str:
        return self._id

    @property
    def workspace(self) -> str:
        return str(self._workspace)

    async def send_heartbeat(self, timeout: int = 30) -> None:
        return None

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        # dbt and other tools read ~/.dbt etc.; keep them inside the sandbox.
        env["HOME"] = str(self._home)
        env.pop("DBT_PROFILES_DIR", None)
        env["DBT_SEND_ANONYMOUS_USAGE_STATS"] = "False"
        return env

    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=workdir or self.workspace,
            env=self._env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        out, err, code, timed_out = await _communicate(proc, timeout)
        if timed_out:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return SandboxResult(stdout="", stderr=f"Command timed out after {timeout}s", exit_code=code)
        return SandboxResult(
            stdout=_truncate(out, max_output_bytes),
            stderr=_truncate(err, max_output_bytes),
            exit_code=code if code is not None else -1,
        )

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self._workspace / p

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult:
        p = self._resolve(path)
        try:
            data = p.read_bytes()
        except OSError as e:
            return SandboxResult(stdout="", stderr=str(e), exit_code=1)
        if max_bytes is not None:
            data = data[:max_bytes]
        return SandboxResult(stdout=data.decode("utf-8", errors="replace"), stderr="", exit_code=0)

    async def write_file(
        self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60
    ) -> SandboxResult:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode() if isinstance(content, str) else content)
        if executable:
            p.chmod(0o755)
        return SandboxResult(stdout="", stderr="", exit_code=0)

    async def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        shutil.copytree(local_dir, self._resolve(remote_dir), dirs_exist_ok=True)

    async def cleanup(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)


class DockerSandbox:
    """One long-running container per rollout, driven with ``docker exec``."""

    def __init__(self, container: str, workspace: str = "/workspace"):
        self._container = container
        self._workspace = workspace

    @classmethod
    async def create(
        cls,
        image: str,
        networks: list[str] | None = None,
        workspace: str = "/workspace",
        cpus: float | None = 2.0,
        memory: str | None = "4g",
        block_hosts: tuple[str, ...] = GROUND_TRUTH_HOSTS,
    ) -> DockerSandbox:
        name = f"eltrl-{uuid.uuid4().hex[:10]}"
        networks = list(networks or [])
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "-w",
            workspace,
            "-e",
            "DBT_SEND_ANONYMOUS_USAGE_STATS=False",
        ]
        if networks:
            cmd += ["--network", networks[0]]
        if cpus:
            cmd += ["--cpus", str(cpus)]
        if memory:
            cmd += ["--memory", memory]
        cmd += [image, "sleep", "infinity"]
        await _docker(cmd, timeout=120)
        sandbox = cls(name, workspace)
        try:
            for net in networks[1:]:
                await _docker(["docker", "network", "connect", net, name], timeout=60)
            await sandbox.run_command(f"mkdir -p {shlex.quote(workspace)}", workdir="/")
            if block_hosts:
                # Written after start: `--add-host` drops IPv6 entries when the daemon has
                # IPv6 disabled, and the name would then still resolve over IPv6.
                lines = "".join(f"0.0.0.0 {h}\n:: {h}\n" for h in block_hosts)
                res = await sandbox.run_command(f"printf {shlex.quote(lines)} >> /etc/hosts", workdir="/")
                if res.exit_code != 0:
                    raise RuntimeError(f"Could not update /etc/hosts in {name}: {res.stderr}")
        except Exception:
            await sandbox.cleanup()
            raise
        return sandbox

    @property
    def sandbox_id(self) -> str:
        return self._container

    @property
    def workspace(self) -> str:
        return self._workspace

    async def send_heartbeat(self, timeout: int = 30) -> None:
        return None

    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        # `timeout` inside the container: killing `docker exec` would not stop the command.
        inner = f"timeout -k 5 {int(timeout)} bash -c {shlex.quote(command)}"
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            "-w",
            workdir or self._workspace,
            self._container,
            "bash",
            "-c",
            inner,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err, code, timed_out = await _communicate(proc, timeout + 30)
        if timed_out:
            proc.kill()
            await proc.wait()
        if timed_out or code == TIMEOUT_EXIT_CODE:
            return SandboxResult(
                stdout=_truncate(out, max_output_bytes),
                stderr=f"Command timed out after {timeout}s",
                exit_code=TIMEOUT_EXIT_CODE,
            )
        return SandboxResult(
            stdout=_truncate(out, max_output_bytes),
            stderr=_truncate(err, max_output_bytes),
            exit_code=code if code is not None else -1,
        )

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult:
        cmd = f"head -c {int(max_bytes)} {shlex.quote(path)}" if max_bytes else f"cat {shlex.quote(path)}"
        return await self.run_command(cmd, workdir="/", timeout=timeout, max_output_bytes=10**9)

    async def write_file(
        self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60
    ) -> SandboxResult:
        data = content.encode() if isinstance(content, str) else content
        q = shlex.quote(path)
        script = f'mkdir -p "$(dirname {q})" && cat > {q}' + (f" && chmod +x {q}" if executable else "")
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            "-i",
            self._container,
            "bash",
            "-c",
            script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err, code, _ = await _communicate(proc, timeout, stdin=data)
        return SandboxResult(stdout=_truncate(out, None), stderr=_truncate(err, None), exit_code=code or 0)

    async def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        await self.run_command(f"mkdir -p {shlex.quote(remote_dir)}", workdir="/")
        await _docker(["docker", "cp", f"{local_dir}/.", f"{self._container}:{remote_dir}"], timeout=300)

    async def cleanup(self) -> None:
        try:
            await _docker(["docker", "rm", "-f", self._container], timeout=60)
        except Exception as e:  # cleanup must not mask the real error
            logger.warning("Failed to remove container %s: %s", self._container, e)


async def _docker(cmd: list[str], timeout: float) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err, code, timed_out = await _communicate(proc, timeout)
    if timed_out:
        proc.kill()
        await proc.wait()
        raise TimeoutError(f"{' '.join(cmd[:3])} timed out after {timeout}s")
    if code != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed ({code}): {err.decode(errors='replace').strip()}")
    return out.decode()
