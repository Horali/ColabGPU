# ColabGPU

Headless 24/7 Google Colab `G4` / `A100` / `H100` autonomous GPU factory powered by `google-colab-cli` in WSL2 `Ubuntu`, plus the legacy `cloudflared` SSH bridge (`colab.ps1`).

## Headless 24/7 `G4` Factory (`g4.ps1`)

### 1. One-Time Setup & Login
```powershell
# Re-install/verify google-colab-cli + PlaintextKeyring in WSL2 Ubuntu (already run once)
wsl -d Ubuntu -- bash /mnt/c/Users/child/PROJECTS/ColabGPU/wsl/install_colab_cli.sh

# Complete the one-time 10-second Google OAuth login (horalixscripts11@gmail.com)
.\g4.ps1 auth
```

### 2. Inspect, Feed & Start 24/7 `G4` Workers
```powershell
# Preview permanent-value pipelines (ClipMaker M6, MetaculusBot, QuantBot, DataCrunch #2)
.\g4.ps1 feed -DryRun

# Prepare local bundles and enqueue ready jobs
.\g4.ps1 feed

# Start 1 (or 2) detached background G4 workers with 1,700 CU safety cap & 5-min idle auto-stop
.\g4.ps1 start -Workers 1 -CuCap 1700

# Check queue, CU burn, and active Colab sessions
.\g4.ps1 status

# Stop background daemons and terminate active Colab VMs immediately
.\g4.ps1 stop
```

### 3. Enqueue Custom Jobs
```powershell
.\g4.ps1 enqueue --name my_job --project QuantBot --script C:\path\to\train.py --gpu G4 --upload C:\path\to\bundle.zip --download "/content/drive/MyDrive/QuantBot_ML/exports/*.zip=C:\Users\child\PROJECTS\ColabGPU\outputs\my_job"
```

### Hard Guards
- **GPU Guard (`g4.ps1` factory only):** Immediately runs `colab stop` and aborts if Colab allocates `L4`, `T4`, or CPU. Only `G4` (`RTX PRO 6000 Blackwell`), `A100`, or `H100` are allowed on this path.
- **Default GPU is `L4` on `xscripts5`:** Use `scripts/run_x5_overnight_queue.py --gpu-tier l4`. Use `G4` only for a job that truly needs it (`"gpu_tier": "g4"` on the job).
- **Zero Drive Mount:** Notebooks calling `google.colab.drive.mount` get a local `/content/drive/MyDrive` stub and pull/push via `colab upload` / `colab download`, never touching Google Drive (`mlbb-bbai-lab`).
- **Zero Idle Burn:** Workers auto-stop VMs after `5` minutes of an empty queue or as soon as estimated CU reaches `--cu-cap` (`1700`).

---

## Legacy SSH Bridge (`colab.ps1`)
Kept intact as a manual interactive fallback via `cloudflared.exe` and `colab_key`.
```powershell
.\colab.ps1 -SetHost <your-subdomain>.trycloudflare.com
.\colab.ps1 nvidia-smi
```
