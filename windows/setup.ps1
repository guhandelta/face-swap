# Fast Swap + head swap setup for a Windows PC with an NVIDIA GPU (e.g. Shadow PC).
# Run from the fast-swap folder in PowerShell:
#     powershell -ExecutionPolicy Bypass -File windows\setup.ps1
# It is safe to run again; finished steps are skipped. Total download is about 25 GB.
#
# What it installs (all inside this folder unless noted):
#   .venv\            Fast Swap's Python environment, with GPU ONNX Runtime
#   models\           face swap models (scripts\download_models.py --extras)
#   ComfyUI\          ComfyUI + ComfyUI-GGUF, in its own Python environment with PyTorch (CUDA)
#   ComfyUI\models\   FLUX.1 Kontext [dev] Q5 GGUF, T5 + CLIP text encoders, VAE
# FLUX.1 Kontext [dev] is under the FLUX.1 [dev] Non-Commercial License.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
# Run a native command and stop the script if it fails (PowerShell doesn't by default).
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE -ne 0) { Write-Host "Failed: $args" -ForegroundColor Red; exit 1 } }
function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Host "Missing '$cmd'. $hint" -ForegroundColor Red; exit 1
    }
}

# Keep pip's cache and temp files on this drive: the system drive is often nearly full,
# and the PyTorch download alone is several GB.
$Tmp = Join-Path $Root ".setup-tmp"
New-Item -ItemType Directory -Force -Path $Tmp | Out-Null
$env:TMP = $Tmp; $env:TEMP = $Tmp
$env:PIP_CACHE_DIR = Join-Path $Tmp "pip-cache"

Step "Checking tools"
Need "py" "Install Python 3.12 with: winget install -e --id Python.Python.3.12   (then open a new PowerShell window)"
Need "git" "Install Git with: winget install -e --id Git.Git   (then open a new PowerShell window)"
& py -3.12 --version
if ($LASTEXITCODE -ne 0) { Write-Host "Python 3.12 not found. Run: winget install -e --id Python.Python.3.12" -ForegroundColor Red; exit 1 }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$free = (Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$((Split-Path -Qualifier $Root))'").FreeSpace / 1GB
Write-Host ("Free disk: {0:N0} GB" -f $free)
if ($free -lt 30) { Write-Host "Less than 30 GB free; the downloads may not fit." -ForegroundColor Yellow }

Step "Fast Swap environment (.venv)"
if (-not (Test-Path .venv)) { & py -3.12 -m venv .venv }
$Py = Join-Path $Root ".venv\Scripts\python.exe"
Run $Py -m pip install --upgrade pip
Run $Py -m pip install -r requirements.txt
# Swap CPU ONNX Runtime for the GPU build, with CUDA + cuDNN libraries from pip.
& $Py -m pip uninstall -y onnxruntime
Run $Py -m pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"
Run $Py -c "import onnxruntime as o; o.preload_dlls(); print('ONNX Runtime providers:', o.get_available_providers())"

Step "Face swap models"
Run $Py scripts\download_models.py --extras

Step "ComfyUI"
if (-not (Test-Path ComfyUI)) { Run git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ComfyUI }
if (-not (Test-Path ComfyUI\custom_nodes\ComfyUI-GGUF)) {
    Run git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git ComfyUI\custom_nodes\ComfyUI-GGUF
}
if (-not (Test-Path ComfyUI\.venv)) { & py -3.12 -m venv ComfyUI\.venv }
$CPy = Join-Path $Root "ComfyUI\.venv\Scripts\python.exe"
Run $CPy -m pip install --upgrade pip
Run $CPy -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
Run $CPy -m pip install -r ComfyUI\requirements.txt -r ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
Run $CPy -c "import torch; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

Step "FLUX.1 Kontext models for ComfyUI (~15 GB)"
$HF = "https://huggingface.co"
$files = @(
    @{ url = "$HF/QuantStack/FLUX.1-Kontext-dev-GGUF/resolve/main/flux1-kontext-dev-Q5_K_M.gguf"; dest = "ComfyUI\models\unet\flux1-kontext-dev-Q5_K_M.gguf" },
    @{ url = "$HF/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors"; dest = "ComfyUI\models\text_encoders\t5xxl_fp8_e4m3fn_scaled.safetensors" },
    @{ url = "$HF/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors"; dest = "ComfyUI\models\text_encoders\clip_l.safetensors" },
    @{ url = "$HF/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors"; dest = "ComfyUI\models\vae\ae.safetensors" }
)
foreach ($f in $files) {
    if (Test-Path $f.dest) { Write-Host "already present: $($f.dest)"; continue }
    New-Item -ItemType Directory -Force -Path (Split-Path $f.dest) | Out-Null
    Write-Host "downloading $($f.url)"
    # curl.exe ships with Windows 10/11 and resumes (-C -) if interrupted.
    curl.exe -L --fail -C - -o "$($f.dest).part" $f.url
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Download failed. Get the file manually from the URL above and save it as $($f.dest)" -ForegroundColor Red
        exit 1
    }
    Move-Item "$($f.dest).part" $f.dest
}

Step "Done"
Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
Write-Host "Start ComfyUI:   windows\start_comfy.bat   (leave it running)"
Write-Host "Start Fast Swap: windows\start_fastswap.bat, then open http://127.0.0.1:8000"
