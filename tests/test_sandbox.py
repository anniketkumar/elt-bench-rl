from __future__ import annotations

import shutil
import subprocess

import pytest

from elt_bench_rl.sandbox import DockerSandbox, LocalSandbox

DOCKER_IMAGE = "python:3.12-slim"


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "image", "inspect", DOCKER_IMAGE], check=True, capture_output=True, timeout=30
        )
        return True
    except Exception:
        return False


async def _exercise(sandbox, tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "config.yaml").write_text("a: 1\n")
    await sandbox.upload_dir(tmp_path / "base", sandbox.workspace)

    res = await sandbox.run_command("cat config.yaml && pwd")
    assert res.exit_code == 0 and "a: 1" in res.stdout and sandbox.workspace in res.stdout

    await sandbox.write_file(f"{sandbox.workspace}/dir/run.sh", "echo hi", executable=True)
    assert (await sandbox.run_command("./dir/run.sh")).stdout.strip() == "hi"
    assert (await sandbox.read_file(f"{sandbox.workspace}/dir/run.sh")).stdout == "echo hi"

    res = await sandbox.run_command("echo out; echo err >&2; exit 3")
    assert (res.exit_code, res.stdout.strip(), res.stderr.strip()) == (3, "out", "err")

    res = await sandbox.run_command("sleep 30", timeout=2)
    assert res.exit_code == 124 and "timed out" in res.stderr

    res = await sandbox.run_command("python3 -c 'print(\"x\" * 100000)'", max_output_bytes=1000)
    assert len(res.stdout) < 1100 and "truncated" in res.stdout


async def test_local_sandbox(tmp_path):
    sandbox = await LocalSandbox.create()
    try:
        await _exercise(sandbox, tmp_path)
        # HOME points inside the sandbox, so dbt profiles never touch the real home.
        home = (await sandbox.run_command("echo $HOME")).stdout.strip()
        assert home.startswith(str(sandbox._root))
    finally:
        await sandbox.cleanup()
    assert not sandbox._root.exists()


@pytest.mark.skipif(not _docker_ready(), reason=f"docker or the {DOCKER_IMAGE} image is not available")
async def test_docker_sandbox(tmp_path):
    sandbox = await DockerSandbox.create(DOCKER_IMAGE, networks=None)
    try:
        await _exercise(sandbox, tmp_path)
        # Ground-truth hosts resolve only to dead addresses inside the container,
        # over IPv4 and IPv6.
        res = await sandbox.run_command("getent ahosts huggingface.co; getent hosts huggingface.co")
        addresses = {line.split()[0] for line in res.stdout.splitlines() if line.strip()}
        assert addresses and addresses <= {"0.0.0.0", "::"}, res.stdout
    finally:
        await sandbox.cleanup()
