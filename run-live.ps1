param([int]$Camera=0,[double]$UpdateSeconds=1.0,[double]$Threshold=0.3,[switch]$SelfTest)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$liveArgs=@((Join-Path $PSScriptRoot 'live.py'),'--camera',$Camera,'--update-seconds',$UpdateSeconds,'--threshold',$Threshold)
if ($SelfTest) { $liveArgs+='--self-test' }
& $python -u @liveArgs
if ($LASTEXITCODE -ne 0) { throw "Live demo exited with code $LASTEXITCODE" }
