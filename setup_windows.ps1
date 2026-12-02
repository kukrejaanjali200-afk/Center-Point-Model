# Creates .venv and installs everything CenterPoint needs (Windows, NVIDIA GPU).
# Run from the project folder:
#     powershell -ExecutionPolicy Bypass -File setup_windows.ps1
#
# Tested version set (MMDetection3D 1.4.0 needs these exact ranges):
#   Python 3.10 | torch 2.1.0 + CUDA 11.8 | mmcv 2.1.0 | mmdet 3.2.0 | mmengine 0.10.4 | numpy 1.26.4

$ErrorActionPreference = "Continue"   # failures are caught by Check after each step

function Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nFAILED: $what" -ForegroundColor Red
        Write-Host "See the Troubleshooting section in README.md"
        exit 1
    }
}

Step "1/6  Checking for Python 3.10"
py -3.10 --version
Check "Python 3.10 not found. Install it from python.org (Windows installer, 64-bit) and tick 'Add to PATH'."

Step "2/6  Creating the virtual environment .venv"
if (-not (Test-Path ".venv")) { py -3.10 -m venv .venv; Check "creating .venv" }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip; Check "upgrading pip"

Step "3/6  Installing PyTorch 2.1.0 with CUDA 11.8 (about 2.5 GB, this takes a while)"
& $py -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
Check "installing PyTorch"

Step "4/6  Installing numpy and mmengine"
& $py -m pip install numpy==1.26.4 yapf==0.40.1 mmengine==0.10.4 matplotlib
Check "installing numpy / mmengine"

Step "5/6  Installing mmcv 2.1.0 (prebuilt with CUDA ops)"
# --only-binary stops pip from trying to compile mmcv for hours if no prebuilt wheel matches
& $py -m pip install mmcv==2.1.0 --only-binary mmcv -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
Check "installing mmcv (no prebuilt wheel matched - check that Python is 3.10 and torch is 2.1.0+cu118)"

Step "6/6  Installing mmdet and mmdet3d"
& $py -m pip install mmdet==3.2.0 mmdet3d==1.4.0 numpy==1.26.4
Check "installing mmdet / mmdet3d"

Step "Checking the installation"
& $py check_setup.py
Check "check_setup.py"

Write-Host "`nSetup finished. In VS Code select the interpreter .venv\Scripts\python.exe" -ForegroundColor Green
