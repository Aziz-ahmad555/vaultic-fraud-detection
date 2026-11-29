<#
  Background processes of tools/platform.ps1 (D246, D248): start one with its logs and pid file, test it,
  and stop it with EVERY process it started (npm starts node, which starts Vite; uvicorn may start
  workers). Dot-sourced by platform.ps1 and by tests/test_platform_script.py. Uses $StateDir and $DryRun
  from the caller. Works in Windows PowerShell 5.1 and in pwsh on Linux.
#>

function Show-Step([string]$text) { Write-Host "-- $text" }

function Start-Background([string]$name, [string]$exe, [string[]]$arguments, [string]$workdir, [hashtable]$extraEnv) {
    $log = Join-Path $StateDir "$name.log"
    $line = "$exe " + ($arguments -join " ")
    if ($DryRun) { Write-Host "DRYRUN start $name in background: $line (log $log)"; return }
    if ($extraEnv) { foreach ($k in $extraEnv.Keys) { Set-Item -Path "env:$k" -Value $extraEnv[$k] } }
    $hidden = Get-HiddenWindow
    $p = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $workdir -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err" @hidden
    Set-Content -Path (Join-Path $StateDir "$name.pid") -Value $p.Id -Encoding ascii
    Show-Step "$name started (pid $($p.Id), log $log)"
}

function Get-HiddenWindow {
    # -WindowStyle exists only on Windows
    if ([Environment]::OSVersion.Platform -eq "Win32NT") { return @{ WindowStyle = "Hidden" } }
    return @{}
}

function Get-ProcessSnapshot {
    # every process once: id, parent id, start time (one consistent view for the whole tree)
    if ([Environment]::OSVersion.Platform -eq "Win32NT") {
        return @(Get-CimInstance Win32_Process | ForEach-Object {
            [pscustomobject]@{ Id = [int]$_.ProcessId; Parent = [int]$_.ParentProcessId; Started = $_.CreationDate }
        })
    }
    return @(Get-Process | ForEach-Object {
        $parent = $null
        try { $parent = $_.Parent.Id } catch {}
        $started = $null
        try { $started = $_.StartTime } catch {}
        [pscustomobject]@{ Id = [int]$_.Id; Parent = $(if ($null -ne $parent) { [int]$parent } else { -1 }); Started = $started }
    })
}

function Get-ProcessTree([int]$rootId, [datetime]$notBefore) {
    # the root (if still running) and all its descendants, breadth first; only processes started at or after $notBefore,
    # so a reused pid of an older, unrelated process is never included (D248)
    $all = Get-ProcessSnapshot
    $byParent = @{}
    foreach ($p in $all) {
        if ($null -eq $p.Started -or $p.Started -lt $notBefore) { continue }
        if (-not $byParent.ContainsKey($p.Parent)) { $byParent[$p.Parent] = New-Object System.Collections.ArrayList }
        [void]$byParent[$p.Parent].Add($p.Id)
    }
    $tree = New-Object System.Collections.ArrayList
    $root = $all | Where-Object { $_.Id -eq $rootId -and $null -ne $_.Started -and $_.Started -ge $notBefore }
    if ($root) { [void]$tree.Add($rootId) }
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($rootId)  # an exited root's orphans still carry its id as their parent
    $seen = @{ $rootId = $true }
    while ($queue.Count -gt 0) {
        $id = $queue.Dequeue()
        if (-not $byParent.ContainsKey($id)) { continue }
        foreach ($child in $byParent[$id]) {
            if ($seen.ContainsKey($child)) { continue }
            $seen[$child] = $true
            [void]$tree.Add($child)
            $queue.Enqueue($child)
        }
    }
    return $tree.ToArray()  # callers wrap it in @(): one id or none still gives an array
}

function Stop-Background([string]$name) {
    $pidFile = Join-Path $StateDir "$name.pid"
    if (-not (Test-Path $pidFile)) { return }
    $id = [int](Get-Content $pidFile)
    if ($DryRun) { Write-Host "DRYRUN stop $name (pid $id and every process it started)"; return }
    $notBefore = (Get-Item $pidFile).LastWriteTime.AddSeconds(-60)
    $tree = @(Get-ProcessTree $id $notBefore)
    if ($tree.Count -eq 0) {
        Show-Step "$name was not running"
    } else {
        $ordered = @($tree)
        [array]::Reverse($ordered)  # leaves first, the recorded process last
        foreach ($p in $ordered) { try { Stop-Process -Id $p -Force -ErrorAction Stop } catch {} }
        $deadline = (Get-Date).AddSeconds(10)
        do {
            $left = @($ordered | Where-Object { Test-Alive $_ })
            if ($left.Count -eq 0) { break }
            Start-Sleep -Milliseconds 200
        } while ((Get-Date) -lt $deadline)
        if ($left.Count -gt 0) { Show-Step "$name NOT fully stopped: still running $($left -join ', ')" }
        else { Show-Step "$name stopped (pid $id and $($tree.Count - 1) process(es) it started)" }
    }
    Remove-Item $pidFile -Force -Confirm:$false
}

function Test-Alive([int]$id) {
    # a killed Linux process stays listed as a zombie (state Z) until its parent reaps it: that counts as stopped
    if (-not (Get-Process -Id $id -ErrorAction SilentlyContinue)) { return $false }
    $stat = "/proc/$id/stat"
    if ([Environment]::OSVersion.Platform -ne "Win32NT" -and (Test-Path $stat)) {
        try {
            $text = Get-Content $stat -Raw
            $state = $text.Substring($text.LastIndexOf(")") + 2, 1)  # the field after "(name)"
            if ($state -eq "Z" -or $state -eq "X") { return $false }
        } catch {}
    }
    return $true
}

function Test-Running([string]$name) {
    $pidFile = Join-Path $StateDir "$name.pid"
    if (-not (Test-Path $pidFile)) { return $false }
    return [bool](Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue)
}
