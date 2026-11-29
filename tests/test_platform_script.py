"""The one-command script (tools/platform.ps1, Sprint 3 step 3.6, D246), in dry-run mode: it prints every
command and runs none.

- every docker compose command carries `-p vaultic` (another project's stack is never addressed);
- up: disk check, compose up --wait, migrate, then the API and the dashboard; no password is printed and
  the users are seeded only when their passwords are in the .env file;
- down: stops the two processes, then compose down WITHOUT -v (the data stays) unless -Wipe is given.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL = shutil.which("pwsh") or (shutil.which("powershell") if os.name == "nt" else None)

pytestmark = pytest.mark.skipif(
    SHELL is None, reason="needs PowerShell (pwsh or Windows PowerShell)"
)


def _run(*args, env_file: Path) -> str:
    out = subprocess.run([SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                          str(ROOT / "tools" / "platform.ps1"), *args, "-DryRun", "-EnvFile", str(env_file)],
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    if (
        out.returncode != 0
    ):  # one GitHub annotation per line, so the error is readable without the log
        for line in (out.stderr or out.stdout).splitlines()[:20]:
            print(f"::error::platform.ps1: {line}")
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def test_up_runs_the_steps_in_order_with_the_project_name_and_prints_no_password(tmp_path):
    env = tmp_path / ".env"
    env.write_text("POSTGRES_PASSWORD=pg-secret-value\nVAULTIC_SEED_PASSWORD_ANALYST1=analyst-secret-1\n",
                   encoding="utf-8")  # fmt: skip
    out = _run("up", env_file=env)
    lines = [ln for ln in out.splitlines() if ln.startswith("DRYRUN")]
    compose = [ln for ln in lines if " compose " in ln]
    assert compose and all(" -p vaultic " in ln for ln in compose)
    order = [
        "disk_space.py",
        "up -d --wait",
        "vaultic.infra.db migrate",
        "start api",
        "start dashboard",
    ]
    pos = [next(i for i, ln in enumerate(lines) if key in ln) for key in order]
    assert pos == sorted(pos)
    assert "--profile full" in compose[0]
    assert "not seeding" in out and "VAULTIC_SEED_PASSWORD_ADMIN1" in out  # one password is missing
    assert "vaultic.infra.users seed" not in "\n".join(lines)
    assert "pg-secret-value" not in out and "analyst-secret-1" not in out
    # D247: the dashboard listens on the API's host, so the SameSite=strict refresh cookie is sent
    dashboard = next(ln for ln in lines if "start dashboard" in ln)
    assert "npm run dev -- --host 127.0.0.1" in dashboard


def test_up_seeds_when_both_passwords_are_in_env_and_profiles_choose_the_services(tmp_path):
    env = tmp_path / ".env"
    env.write_text("VAULTIC_SEED_PASSWORD_ANALYST1=a-long-password-1\nVAULTIC_SEED_PASSWORD_ADMIN1=a-long-password-2\n",
                   encoding="utf-8")  # fmt: skip
    out = _run("up", "-Profile", "cache", env_file=env)
    assert "DRYRUN" in out and "vaultic.infra.users seed" in out and "a-long-password" not in out
    assert "--profile cache" in out
    db_only = _run("up", "-Profile", "db", env_file=env)
    assert "--profile" not in [ln for ln in db_only.splitlines() if "up -d --wait" in ln][0]


def test_down_keeps_the_data_and_status_only_reads(tmp_path):
    env = tmp_path / ".env"
    env.write_text("", encoding="utf-8")
    down = [ln for ln in _run("down", env_file=env).splitlines() if " compose " in ln]
    assert len(down) == 1 and " -p vaultic " in down[0] and down[0].rstrip().endswith("down")
    assert " -v" not in down[0] and "volume rm" not in "\n".join(down)
    status = [ln for ln in _run("status", env_file=env).splitlines() if " compose " in ln]
    assert len(status) == 1 and status[0].rstrip().endswith(" ps")


# ---- D248: down stops the whole process tree up started ------------------------------------------

_TREE = r"""
$ErrorActionPreference = "Stop"
$StateDir = '{state}'; $DryRun = $false
. '{procs}'
if ([Environment]::OSVersion.Platform -eq "Win32NT") {{
    $exe = "cmd.exe"; $arguments = @("/c", "cmd /c ping -n 300 127.0.0.1 >nul")   # cmd -> cmd -> ping
}} else {{
    # script files, not nested quotes: Start-Process on Linux joins and re-splits the arguments
    Set-Content -Path (Join-Path $StateDir "child.sh") -Value "sleep 300; true"
    Set-Content -Path (Join-Path $StateDir "parent.sh") -Value ("sh '" + (Join-Path $StateDir "child.sh") + "'; true")
    $exe = "sh"; $arguments = @((Join-Path $StateDir "parent.sh"))                  # sh -> sh -> sleep
}}
Start-Background "tree" $exe $arguments '{state}' $null
$id = [int](Get-Content (Join-Path $StateDir "tree.pid"))
$deadline = (Get-Date).AddSeconds(20)
do {{ $tree = @(Get-ProcessTree $id (Get-Date).AddMinutes(-5)); Start-Sleep -Milliseconds 300 }}
while ($tree.Count -lt 3 -and (Get-Date) -lt $deadline)
Write-Host ("TREE " + ($tree -join ","))
if ('{orphan}' -eq 'yes') {{ Stop-Process -Id $id -Force; Start-Sleep -Milliseconds 500 }}
Stop-Background "tree"
$alive = @($tree | Where-Object {{ Test-Alive $_ }})
Write-Host ("ALIVE " + ($alive -join ","))
Write-Host ("PIDFILE " + (Test-Path (Join-Path $StateDir "tree.pid")))
"""


def _tree(tmp_path, orphan: bool) -> dict:
    script = tmp_path / "tree.ps1"
    script.write_text(_TREE.format(state=tmp_path, procs=ROOT / "tools" / "platform_procs.ps1",
                                   orphan="yes" if orphan else "no"), encoding="utf-8")  # fmt: skip
    out = subprocess.run([SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    for line in (out.stdout + out.stderr).splitlines()[:20]:  # readable in CI without the log
        print(f"::warning::tree test: {line}")
    assert out.returncode == 0, out.stdout + out.stderr
    lines = dict(ln.split(" ", 1) if " " in ln else (ln, "") for ln in out.stdout.splitlines())
    return {"tree": [x for x in lines.get("TREE", "").split(",") if x],
            "alive": [x for x in lines.get("ALIVE", "").split(",") if x],
            "pidfile": lines.get("PIDFILE"), "out": out.stdout}  # fmt: skip


def test_stop_background_stops_the_grandchildren_too(tmp_path):
    r = _tree(tmp_path, orphan=False)
    assert len(r["tree"]) >= 3, r["out"]  # the recorded process, its child and its grandchild
    assert r["alive"] == [], r["out"]  # before D248 the grandchild (Vite) survived
    assert r["pidfile"] == "False" and "stopped (pid" in r["out"]


@pytest.mark.skipif(
    os.name != "nt", reason="Linux reparents orphans to init; Windows keeps the parent id"
)
def test_stop_background_finds_the_orphans_of_an_exited_process(tmp_path):
    r = _tree(tmp_path, orphan=True)
    assert len(r["tree"]) >= 3, r["out"]
    assert r["alive"] == [], r["out"]
