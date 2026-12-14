# Dot-source in a dedicated PowerShell window at the repository root.
$d = (Resolve-Path "$PSScriptRoot\..\experiments\E16").Path
$env:MFA_ROOT_DIR = "$d\mfa"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:PATH = "$d\env;$d\env\Library\bin;$d\env\Scripts;$env:PATH"
$mfa = "$d\env\Scripts\mfa.exe"
$model = "$d\russian_mfa.zip"
$dict = "$d\russian.dict"
if (!(Test-Path $mfa)) { throw "Missing MFA environment at $d\env" }
