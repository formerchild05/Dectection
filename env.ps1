$taskRoot = $PSScriptRoot
$env:TEMP = Join-Path $taskRoot 'temp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $taskRoot 'cache\pip'
$env:TORCH_HOME = Join-Path $taskRoot 'cache\torch'
$env:HF_HOME = Join-Path $taskRoot 'cache\huggingface'
$env:UV_CACHE_DIR = Join-Path $taskRoot 'cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $taskRoot 'runtime'
$env:PYTHONNOUSERSITE = '1'
Write-Host "Action detection environment: $taskRoot"

$env:UV_PYTHON_BIN_DIR = Join-Path $taskRoot 'runtime\bin'
