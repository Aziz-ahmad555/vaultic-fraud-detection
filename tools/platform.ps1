<#
.SYNOPSIS
  Vaultic platform in one command (Sprint 3 step 3.6, D246).

.DESCRIPTION
  up      disk check (D239); start the compose services of the profile and wait for their health checks;
          migrate; seed the test users when their passwords are in .env; start the API and the dashboard
          in the background; print the URLs and the user names (never a password).
  down    stop the API and the dashboard, then the compose services. The data stays in the vaultic-*
          volumes unless -Wipe is given: then the volumes are listed and deleted only after you type WIPE.
  status  the compose services, the API's /api/health and the two background processes.

  Every compose command runs with -p vaultic: no other compose project's containers or volumes are ever
  touched. Logs and process ids go to E:\dev-cache\platform (D239: nothing on drive C).

.EXAMPLE
  powershell -File tools/platform.ps1 up
  powershell -File tools/platform.ps1 up -Profile cache
  powershell -File tools/platform.ps1 status
  powershell -File tools/platform.ps1 down
  powershell -File tools/platform.ps1 up -DryRun     # print every command, run none
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet("up", "down", "status")][string]$Command,
    [ValidateSet("db", "cache", "stream", "full")][string]$Profile = "full",
    [string]$EnvFile = "",
    [string]$Python = "",
    [string]$StateDir = "",
    [int]$ApiPort = 8000,
    [switch]$Wipe,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Project = "vaultic"

if (-not $EnvFile) {
    if ($env:VAULTIC_ENV_FILE) { $EnvFile = $env:VAULTIC_ENV_FILE } else { $EnvFile = Join-Path $Repo ".env" }
}
if (-not $StateDir) {
    # D239: logs and process ids on drive E on this Windows machine; the temp folder elsewhere (CI, Linux).
    # Not $IsWindows: Windows PowerShell 5.1 does not have it.
    if ([Environment]::OSVersion.Platform -eq "Win32NT") { $StateDir = "E:\dev-cache\platform" }
    else { $StateDir = Join-Path ([IO.Path]::GetTempPath()) "vaultic-platform" }
}
if (-not $Python) {
    $venv = Join-Path $Repo ".venv\Scripts\python.exe"
    if (Test-Path $venv) { $Python = $venv } else { $Python = "python" }
}

function Show-Step([string]$text) { Write-Host "-- $text" }

function Invoke-Step([string]$exe, [string[]]$arguments) {
    $line = "$exe " + (($arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " ")
    if ($DryRun) { Write-Host "DRYRUN $line"; return }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $line" }
}

function Compose([string[]]$arguments) {
    # -p vaultic on EVERY compose command (D246): another project's stack is never addressed
    $base = @("compose", "-p", $Project, "--env-file", $EnvFile, "-f", (Join-Path $Repo "docker-compose.yml"))
    Invoke-Step "docker" ($base + $arguments)
}

function Get-Profiles {
    switch ($Profile) {
        "db" { return @() }
        "cache" { return @("--profile", "cache") }
        "stream" { return @("--profile", "stream") }
        "full" { return @("--profile", "full") }
    }
}

function Read-EnvKeys {
    $keys = @{}
    if (Test-Path $EnvFile) {
        foreach ($line in Get-Content $EnvFile) {
            if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') { $keys[$Matches[1]] = $Matches[2].Trim() }
        }
    }
    return $keys
}

function Start-Background([string]$name, [string]$exe, [string[]]$arguments, [string]$workdir, [hashtable]$extraEnv) {
    $log = Join-Path $StateDir "$name.log"
    $line = "$exe " + ($arguments -join " ")
    if ($DryRun) { Write-Host "DRYRUN start $name in background: $line (log $log)"; return }
    foreach ($k in $extraEnv.Keys) { Set-Item -Path "env:$k" -Value $extraEnv[$k] }
    $p = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $workdir -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    Set-Content -Path (Join-Path $StateDir "$name.pid") -Value $p.Id -Encoding ascii
    Show-Step "$name started (pid $($p.Id), log $log)"
}

function Stop-Background([string]$name) {
    $pidFile = Join-Path $StateDir "$name.pid"
    if (-not (Test-Path $pidFile)) { return }
    $id = [int](Get-Content $pidFile)
    if ($DryRun) { Write-Host "DRYRUN stop $name (pid $id and its child processes)"; return }
    # the process and its children (npm starts node; python may start workers), by parent id
    $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$id" -ErrorAction SilentlyContinue
    foreach ($c in $children) { try { Stop-Process -Id $c.ProcessId -Force -ErrorAction Stop } catch {} }
    try { Stop-Process -Id $id -Force -ErrorAction Stop; Show-Step "$name stopped (pid $id)" } catch { Show-Step "$name was not running" }
    Remove-Item $pidFile -Force -Confirm:$false
}

function Test-Running([string]$name) {
    $pidFile = Join-Path $StateDir "$name.pid"
    if (-not (Test-Path $pidFile)) { return $false }
    return [bool](Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue)
}

if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $StateDir | Out-Null }
if (-not (Test-Path $EnvFile) -and -not $DryRun) { throw "no .env at $EnvFile (copy .env.example and fill it in, or pass -EnvFile)" }

switch ($Command) {
    "up" {
        Show-Step "disk check (D239: C and E keep at least 10 GB free)"
        Invoke-Step $Python @((Join-Path (Join-Path $Repo "tools") "disk_space.py"))
        Show-Step "compose services (profile $Profile), waiting for their health checks"
        Compose (@() + (Get-Profiles) + @("up", "-d", "--wait"))
        Show-Step "migrations"
        $env:VAULTIC_ENV_FILE = $EnvFile
        $env:PYTHONPATH = Join-Path $Repo "src"
        Invoke-Step $Python @("-m", "vaultic.infra.db", "migrate")
        $keys = Read-EnvKeys
        $seedNames = @("analyst1", "admin1")
        $missing = @($seedNames | Where-Object { -not $keys["VAULTIC_SEED_PASSWORD_$($_.ToUpper())"] })
        if ($missing.Count -eq 0) {
            Show-Step "test users (passwords from .env, never printed)"
            Invoke-Step $Python @("-m", "vaultic.infra.users", "seed")
        } else {
            Show-Step ("not seeding: set VAULTIC_SEED_PASSWORD_" + (($missing | ForEach-Object { $_.ToUpper() }) -join ", VAULTIC_SEED_PASSWORD_") +
                " in .env, or run `python -m vaultic.infra.users seed` yourself (it prints a generated password once)")
        }
        $apiEnv = @{ "VAULTIC_ENV_FILE" = $EnvFile; "PYTHONPATH" = (Join-Path $Repo "src") }
        if ($Profile -eq "cache" -or $Profile -eq "full") { $apiEnv["VAULTIC_CACHE"] = "redis" }
        Start-Background "api" $Python @("-m", "vaultic.infra.serve", "--port", "$ApiPort") $Repo $apiEnv
        Start-Background "dashboard" "cmd.exe" @("/c", "npm", "run", "dev", "--", "--host", "127.0.0.1") (Join-Path $Repo "dashboard") `
            @{ "VITE_DATA_SOURCE" = "http"; "VITE_API_URL" = "http://127.0.0.1:$ApiPort" }
        Write-Host ""
        Write-Host "API        http://127.0.0.1:$ApiPort  (health: http://127.0.0.1:$ApiPort/api/health)"
        Write-Host "Dashboard  http://127.0.0.1:5173"
        Write-Host ("Test users " + ($seedNames -join ", ") + " (passwords: VAULTIC_SEED_PASSWORD_* in $EnvFile)")
        Write-Host "Stop with: powershell -File tools/platform.ps1 down"
    }
    "status" {
        Compose @("ps")
        foreach ($n in @("api", "dashboard")) { Write-Host ("{0,-10} {1}" -f $n, $(if (Test-Running $n) { "running" } else { "stopped" })) }
        if (-not $DryRun) {
            try { Write-Host ("health     " + (Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 5 | ConvertTo-Json -Compress)) }
            catch { Write-Host "health     the API does not answer" }
        }
    }
    "down" {
        Stop-Background "dashboard"
        Stop-Background "api"
        Compose @("--profile", "full", "down")
        if ($Wipe) {
            # this project's volumes only: the compose project label AND the vaultic- name prefix
            $volumes = @(docker volume ls -q --filter "label=com.docker.compose.project=$Project" | Where-Object { $_ -like "$Project-*" })
            if ($volumes.Count -eq 0) { Show-Step "no vaultic volumes"; break }
            Write-Host "These volumes and ALL their data will be deleted (project $Project only):"
            $volumes | ForEach-Object { Write-Host "  $_" }
            if ($DryRun) { Write-Host "DRYRUN would ask, then: docker volume rm $($volumes -join ' ')"; break }
            $answer = Read-Host "Type WIPE to delete them"
            if ($answer -ceq "WIPE") { Invoke-Step "docker" (@("volume", "rm") + $volumes) } else { Show-Step "nothing deleted" }
        }
    }
}
