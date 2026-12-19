<#
.SYNOPSIS
    Headless 24/7 Google Colab G4 autonomous GPU factory entry point.
.EXAMPLE
    .\g4.ps1 auth
    .\g4.ps1 feed -DryRun
    .\g4.ps1 feed
    .\g4.ps1 start -Workers 1 -CuCap 1700
    .\g4.ps1 status
    .\g4.ps1 watch
    .\g4.ps1 dashboard
    .\g4.ps1 dashboard -Port 8797 -NoBrowser
    .\g4.ps1 stop
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("auth", "whoami", "usage", "status", "watch", "enqueue", "cancel", "feed", "start", "stop", "run-cpu", "dashboard")]
    [string]$Action = "status",

    [switch]$DryRun,
    [int]$Workers = 1,
    [double]$CuCap = 1700.0,
    [double]$IdleStopMin = 5.0,
    [int]$MaxPackedJobs = 4,
    [int]$VramBudgetGb = 80,
    [switch]$NoFeedHook,
    [switch]$NoPreferH100,
    [int]$Port = 8797,
    [switch]$NoBrowser,
    [switch]$Foreground,
    [string]$FactoryRoot = "",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$QueueDir = Join-Path $Root "queue"
$LogsDir = Join-Path $Root "logs"
$PythonExe = (Get-Command python).Source
$PythonWExe = Join-Path (Split-Path $PythonExe -Parent) "pythonw.exe"
if (-not (Test-Path $PythonWExe)) {
    $PythonWExe = $PythonExe
}
$WslEnv = "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env.sh"

New-Item -ItemType Directory -Path $QueueDir -Force | Out-Null
New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

function Invoke-FactoryPy {
    param([string[]]$PyArgs)
    Push-Location $Root
    try {
        & $PythonExe @PyArgs | Out-Host
        return $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

switch ($Action) {
    "auth" {
        Write-Host "Starting one-time WSL2 Colab OAuth login (PlaintextKeyring)..." -ForegroundColor Cyan
        Write-Host "Sign in with horalixscripts11@gmail.com when prompted." -ForegroundColor Yellow
        & wsl.exe -d Ubuntu -- bash -c "sed -i 's/\r$//' /mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_auth.sh 2>/dev/null || true; bash /mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_auth.sh"
        exit $LASTEXITCODE
    }

    "whoami" {
        $rc = Invoke-FactoryPy @("-m", "factory.cli", "probe", "whoami")
        exit $rc
    }

    "usage" {
        $rc = Invoke-FactoryPy @("-m", "factory.cli", "probe", "usage")
        exit $rc
    }

    "watch" {
        $pyArgs = if ($ExtraArgs -and ($ExtraArgs -contains "--check")) {
            @("-m", "factory.watchdog") + $ExtraArgs
        } elseif ($ExtraArgs) {
            @("-m", "factory.watchdog", "--summary") + $ExtraArgs
        } else {
            @("-m", "factory.watchdog", "--summary")
        }
        $rc = Invoke-FactoryPy $pyArgs
        exit $rc
    }

    "status" {
        Write-Host "=== ColabGPU G4 Factory Status ===" -ForegroundColor Cyan
        $null = Invoke-FactoryPy @("-m", "factory.cli", "status", "--cu-cap", "$CuCap")

        Write-Host "`nWorkers:" -ForegroundColor Cyan
        $pidFiles = Get-ChildItem $QueueDir -Filter "worker_*.pid" -ErrorAction SilentlyContinue
        if (-not $pidFiles) {
            Write-Host "  (no background PID files registered)"
        } else {
            foreach ($pf in $pidFiles) {
                $pidVal = (Get-Content $pf.FullName -Raw).Trim()
                $proc = if ($pidVal) { Get-Process -Id ([int]$pidVal) -ErrorAction SilentlyContinue } else { $null }
                $state = if ($proc) { "RUNNING (PID $pidVal)" } else { "STOPPED (stale PID $pidVal)" }
                Write-Host "  - $($pf.BaseName): $state"
            }
        }
        foreach ($tw in 1, 2) {
            $taskName = "ColabGPU-G4-Worker$tw"
            $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
            if ($task) {
                Write-Host "  - Task ${taskName}: $($task.State)"
            }
        }

        Write-Host "`nActive Colab Sessions (WSL):" -ForegroundColor Cyan
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $sessOut = & $PythonExe -c "import sys; sys.path.insert(0, r'$Root'); from factory.colab_runner import ColabRunner; r=ColabRunner(worker_id=1).list_sessions(); txt=(r.stdout or r.stderr or '').strip(); print('  (not authenticated yet - run .\\g4.ps1 auth)' if ('authorize' in txt.lower() or 'eoferror' in txt.lower() or r.returncode != 0) else (txt or '  (none)'))" 2>$null
        $ErrorActionPreference = $prevPref
        if ($sessOut) { $sessOut | Out-Host }
        exit 0
    }

    "enqueue" {
        $pyArgs = @("-m", "factory.cli", "enqueue") + $ExtraArgs
        $rc = Invoke-FactoryPy $pyArgs
        exit $rc
    }

    "cancel" {
        $pyArgs = @("-m", "factory.cli", "cancel") + $ExtraArgs
        $rc = Invoke-FactoryPy $pyArgs
        exit $rc
    }

    "run-cpu" {
        $pyArgs = @("-m", "factory.cpu_runner") + $ExtraArgs
        $rc = Invoke-FactoryPy $pyArgs
        exit $rc
    }

    "feed" {
        if ($DryRun) {
            $rc = Invoke-FactoryPy @("-m", "factory.data_feeder", "--dry-run")
        } else {
            $rc = Invoke-FactoryPy @("-m", "factory.data_feeder", "--enqueue")
        }
        exit $rc
    }

    "start" {
        if ($Workers -lt 1 -or $Workers -gt 2) {
            Write-Error "Workers must be 1 or 2."
            exit 1
        }
        for ($w = 1; $w -le $Workers; $w++) {
            $pidFile = Join-Path $QueueDir "worker_$w.pid"
            if (Test-Path $pidFile) {
                $oldPid = (Get-Content $pidFile -Raw).Trim()
                if ($oldPid -and (Get-Process -Id ([int]$oldPid) -ErrorAction SilentlyContinue)) {
                    Write-Host "Worker $w is already running (PID $oldPid)." -ForegroundColor Yellow
                    continue
                }
                Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
            }
            $argList = @(
                "-m", "factory.g4_daemon",
                "--worker-id", "$w",
                "--cu-cap", "$CuCap",
                "--idle-stop-min", "$IdleStopMin",
                "--capacity-backoff-s", "300",
                "--max-capacity-backoff-s", "1800",
                "--max-packed-jobs", "$MaxPackedJobs",
                "--vram-budget-gb", "$VramBudgetGb"
            )
            if (-not $NoFeedHook) {
                $argList += "--feed-hook"
            }
            if (-not $NoPreferH100) {
                $argList += "--prefer-h100"
            }
            $argStr = ($argList -join " ")
            $taskName = "ColabGPU-G4-Worker$w"
            $taskAction = New-ScheduledTaskAction -Execute $PythonWExe -Argument $argStr -WorkingDirectory $Root
            $taskSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0) -MultipleInstances IgnoreNew
            $taskPrincipal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
            Register-ScheduledTask -TaskName $taskName -Action $taskAction -Settings $taskSettings -Principal $taskPrincipal -Force | Out-Null
            Start-ScheduledTask -TaskName $taskName

            $livePid = $null
            for ($i = 0; $i -lt 10; $i++) {
                Start-Sleep -Milliseconds 500
                if (Test-Path $pidFile) {
                    $cand = (Get-Content $pidFile -Raw).Trim()
                    if ($cand -and (Get-Process -Id ([int]$cand) -ErrorAction SilentlyContinue)) {
                        $livePid = $cand
                        break
                    }
                }
            }
            if ($livePid) {
                Write-Host "Started G4 daemon worker $w via Scheduled Task '$taskName' (PID $livePid) -> log: $LogsDir\daemon_w$w.log" -ForegroundColor Green
            } else {
                Write-Warning "Started Scheduled Task '$taskName', but PID did not appear in $pidFile within 5s. Check $LogsDir\daemon_w$w.log."
            }
        }
        exit 0
    }

    "stop" {
        foreach ($tw in 1, 2) {
            $taskName = "ColabGPU-G4-Worker$tw"
            $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
            if ($task -and $task.State -eq "Running") {
                Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
                Write-Host "Stopped Scheduled Task '$taskName'." -ForegroundColor Yellow
            }
        }
        $pidFiles = Get-ChildItem $QueueDir -Filter "worker_*.pid" -ErrorAction SilentlyContinue
        foreach ($pf in $pidFiles) {
            $pidVal = (Get-Content $pf.FullName -Raw).Trim()
            if ($pidVal) {
                $proc = Get-Process -Id ([int]$pidVal) -ErrorAction SilentlyContinue
                if ($proc) {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                    Write-Host "Stopped daemon $($pf.BaseName) (PID $pidVal)." -ForegroundColor Yellow
                }
            }
            Remove-Item $pf.FullName -Force -ErrorAction SilentlyContinue
        }
        $null = Invoke-FactoryPy @("-m", "factory.cli", "probe", "stop-all", "--workers", "2")
        exit 0
    }

    "dashboard" {
        function Open-InRealChrome {
            param([string]$TargetUrl)
            $chromePaths = @(
                "C:\Program Files\Google\Chrome\Application\chrome.exe",
                "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                (Join-Path $env:LOCALAPPDATA "Google\Chrome\Application\chrome.exe")
            )
            $chromeExe = $chromePaths | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
            if (-not $chromeExe) {
                $cmd = Get-Command chrome.exe -ErrorAction SilentlyContinue
                if ($cmd) { $chromeExe = $cmd.Source }
            }
            if ($chromeExe) {
                Start-Process -FilePath $chromeExe -ArgumentList $TargetUrl | Out-Null
                Write-Host "Opened $TargetUrl in Chrome ($chromeExe)." -ForegroundColor Cyan
            } else {
                Write-Warning "Chrome executable not found. Open $TargetUrl manually in Chrome."
            }
        }

        $dashUrl = "http://127.0.0.1:$Port"
        $healthUrl = "$dashUrl/api/health"

        $existingHealth = $null
        try {
            $existingHealth = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
        } catch {
            $existingHealth = $null
        }

        if ($existingHealth -and $existingHealth.service -eq "colabgpu-dashboard") {
            Write-Host "ColabGPU Dashboard is already running at $dashUrl (root: $($existingHealth.factory_root))." -ForegroundColor Green
            if (-not $NoBrowser) {
                Open-InRealChrome -TargetUrl $dashUrl
            }
            exit 0
        }

        $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($listener) {
            $ownerPid = $listener.OwningProcess
            $ownerProc = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
            $ownerName = if ($ownerProc) { $ownerProc.ProcessName } else { "unknown" }
            Write-Host "ERROR: Port $Port is already in use by PID $ownerPid ($ownerName). Choose another port with -Port <other>." -ForegroundColor Red
            exit 1
        }

        $pyArgs = @(
            "-m", "factory.dashboard",
            "--host", "127.0.0.1",
            "--port", "$Port",
            "--cu-cap", "$CuCap"
        )
        if ($FactoryRoot) {
            $pyArgs += @("--factory-root", $FactoryRoot)
        }
        if ($ExtraArgs) {
            $pyArgs += $ExtraArgs
        }

        if ($Foreground) {
            $rc = Invoke-FactoryPy $pyArgs
            exit $rc
        }

        $outLog = Join-Path $env:TEMP "colabgpu_dashboard_$Port.log"
        if (Test-Path $outLog) {
            Remove-Item $outLog -Force -ErrorAction SilentlyContinue
        }
        $pyArgs += @("--log-file", $outLog)
        $quotedArgs = $pyArgs | ForEach-Object {
            if ($_ -match "\s") { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
        }
        $argStr = $quotedArgs -join " "
        $startedPid = $null
        try {
            $wmi = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
                CommandLine      = "`"$PythonWExe`" $argStr"
                CurrentDirectory = $Root
            } -ErrorAction Stop
            if ($wmi -and $wmi.ReturnValue -eq 0 -and $wmi.ProcessId) {
                $startedPid = [int]$wmi.ProcessId
            }
        } catch {
            $startedPid = $null
        }
        $proc = $null
        if (-not $startedPid) {
            $proc = Start-Process -FilePath $PythonWExe `
                -ArgumentList $argStr `
                -WorkingDirectory $Root `
                -WindowStyle Hidden `
                -PassThru
            $startedPid = $proc.Id
        }

        $ready = $null
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Milliseconds 250
            try {
                $cand = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
                if ($cand -and $cand.service -eq "colabgpu-dashboard") {
                    $ready = $cand
                    break
                }
            } catch {
                if ($proc -and $proc.HasExited) {
                    break
                }
            }
        }

        if (-not $ready) {
            Write-Host "ERROR: Dashboard failed to start on $dashUrl (PID $startedPid)." -ForegroundColor Red
            if (Test-Path $outLog) {
                $errText = (Get-Content $outLog -Raw -ErrorAction SilentlyContinue)
                if ($errText) {
                    Write-Host $errText.Trim() -ForegroundColor Red
                }
            }
            exit 1
        }

        $listenConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        $actualPid = if ($listenConn) { $listenConn.OwningProcess } else { $startedPid }
        Write-Host "Started ColabGPU Dashboard at $dashUrl (PID $actualPid, read-only root: $($ready.factory_root))." -ForegroundColor Green
        Write-Host "Dashboard log: $outLog" -ForegroundColor DarkGray
        if (-not $NoBrowser) {
            Open-InRealChrome -TargetUrl $dashUrl
        }
        exit 0
    }
}
