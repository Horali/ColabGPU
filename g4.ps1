<#
.SYNOPSIS
    Headless 24/7 Google Colab G4 autonomous GPU factory entry point.
.EXAMPLE
    .\g4.ps1 auth
    .\g4.ps1 feed -DryRun
    .\g4.ps1 feed
    .\g4.ps1 start -Workers 1 -CuCap 1700
    .\g4.ps1 status
    .\g4.ps1 stop
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("auth", "whoami", "usage", "status", "enqueue", "cancel", "feed", "start", "stop")]
    [string]$Action = "status",

    [switch]$DryRun,
    [int]$Workers = 1,
    [double]$CuCap = 1700.0,
    [double]$IdleStopMin = 5.0,
    [switch]$NoFeedHook,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$QueueDir = Join-Path $Root "queue"
$LogsDir = Join-Path $Root "logs"
$PythonExe = (Get-Command python).Source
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

    "status" {
        Write-Host "=== ColabGPU G4 Factory Status ===" -ForegroundColor Cyan
        $null = Invoke-FactoryPy @("-m", "factory.cli", "status", "--cu-cap", "$CuCap")

        Write-Host "`nWorkers:" -ForegroundColor Cyan
        $pidFiles = Get-ChildItem $QueueDir -Filter "worker_*.pid" -ErrorAction SilentlyContinue
        if (-not $pidFiles) {
            Write-Host "  (no background daemons registered)"
        } else {
            foreach ($pf in $pidFiles) {
                $pidVal = (Get-Content $pf.FullName -Raw).Trim()
                $proc = Get-Process -Id ([int]$pidVal) -ErrorAction SilentlyContinue
                $state = if ($proc) { "RUNNING (PID $pidVal)" } else { "STOPPED (stale PID $pidVal)" }
                Write-Host "  - $($pf.BaseName): $state"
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
            }
            $argList = @(
                "-m", "factory.g4_daemon",
                "--worker-id", "$w",
                "--cu-cap", "$CuCap",
                "--idle-stop-min", "$IdleStopMin"
            )
            if (-not $NoFeedHook) {
                $argList += "--feed-hook"
            }
            $outLog = Join-Path $LogsDir "daemon_w$w.stdout.log"
            $errLog = Join-Path $LogsDir "daemon_w$w.stderr.log"
            $proc = Start-Process -FilePath $PythonExe -ArgumentList $argList -WorkingDirectory $Root `
                -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
            Set-Content -Path $pidFile -Value $proc.Id
            Write-Host "Started G4 daemon worker $w (PID $($proc.Id)) -> log: $LogsDir\daemon_w$w.log" -ForegroundColor Green
        }
        exit 0
    }

    "stop" {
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
}
