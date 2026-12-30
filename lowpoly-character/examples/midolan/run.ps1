param([string]$Stage = 'all', [string]$Prefix = '')
$s = (Join-Path $PSScriptRoot '..\..\scripts')
$w = $PSScriptRoot
& blender -b --factory-startup --python-exit-code 1 -P "$w\build.py" -- $Stage 2>&1 | Select-String -Pattern 'atlas|TOTAL|Error|Traceback|line ' | ForEach-Object { $_.Line }
if ($LASTEXITCODE) { 'BUILD FAILED'; return }
if (Test-Path -LiteralPath "$w/views" -PathType Container) {
    & python -B -X utf8 "$s\compare.py" "$w\views" "$w\renders" "$w\renders\${Stage}_cmp.jpg" --prefix "$Prefix" --tag "${Stage}_" --views front,left,back
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& python -B -X utf8 "$w\iso.py" $Stage
