$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
$uv = Join-Path $PSScriptRoot 'runtime\bootstrap\bin\uv.exe'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $uv pip install --python $python 'torch==2.1.0+cu118' 'torchvision==0.16.0+cu118' --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE -ne 0) { throw 'PyTorch install failed' }
& $uv pip install --python $python -c (Join-Path $PSScriptRoot 'constraints.txt') numpy opencv-contrib-python mmengine mmdet setuptools sympy importlib-metadata 'https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/mmcv-2.1.0-cp310-cp310-win_amd64.whl' -e (Join-Path $PSScriptRoot 'mmaction2')
if ($LASTEXITCODE -ne 0) { throw 'MMAction2 dependencies install failed' }
& $python (Join-Path $PSScriptRoot 'check-env.py')
if ($LASTEXITCODE -ne 0) { throw 'GPU environment verification failed' }
