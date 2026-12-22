# Launch the Modal loop driver detached at Idle.
# Usage: scripts/launch-modal-loop.ps1 -Init <model on Volume> -Gen <first gen> [-K] [-Games] [-Steps] [-Batch] [-Lr]
#        [-Window] [-MinNew] [-Sims] [-ArenaEvery] [-ArenaLag] [-Shapes] [-TargetSims] [-TargetShare] [-Entropy] [-QSeed 1|0]
#        [-ReplayFraction 0.75] [-PolicyTarget visits|gumbel] [-RootValueWeight 0] [-ExactSubdir datasets-v3]
#        [-UntilGen 0] [-ActionValueWeight 0]
# -Init and -Gen are required: without -Gen the driver trained "generation 0"
# from any checkpoint, and an empty -Init shifted every argument after it.
# -Gen must follow the lineage generation of -Init when it has one. To resume a
# run, name the generation and checkpoint its journal has reached; the driver
# refuses any other and says which they are.
# -ExactSubdir names the exact-table corpus on the Volume; the driver refuses
# to start when it holds no training shards (docs/NEURAL_CHAOS.md has the recipe).
# Shards and checkpoints stay on the Volume; `modal volume get connect4-tables
# models/<name>` fetches one.
# The Modal-environment interpreter comes from C4_MODAL_PYTHON (default D:\PyEnv\modal\Scripts\python.exe).
param([Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Init,
      [Parameter(Mandatory)][ValidateRange(0, 2147483647)][int]$Gen,
      [int]$K = 3, [int]$Games = 4096, [int]$Steps = 6000,
      [int]$Batch = 1024, [double]$Lr = 4e-4, [int]$Window = 4000000, [int]$MinNew = 2000000,
      [ValidateRange(1, 2147483647)][int]$Sims = 128, [int]$ArenaEvery = 5, [int]$ArenaLag = 5, [string]$Shapes = 'all',
      [int]$TargetSims = 0, [double]$TargetShare = 0.25, [double]$Entropy = 0, [int]$QSeed = 1,
      [double]$ReplayFraction = 0.75, [string]$PolicyTarget = 'visits', [double]$RootValueWeight = 0,
      [string]$ExactSubdir = 'datasets-v3', [ValidateRange(0, 2147483647)][int]$UntilGen = 0,
      [double]$ActionValueWeight = 0)
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$root = if ($env:C4_NEURAL_ROOT) { $env:C4_NEURAL_ROOT } else { 'E:\tmp-claude\connect4-tools\neural' }
# The driver creates this too, but the redirected stdout/stderr below need it first.
New-Item -ItemType Directory -Force -Path $root | Out-Null
$python = if ($env:C4_MODAL_PYTHON) { $env:C4_MODAL_PYTHON } else { 'D:\PyEnv\modal\Scripts\python.exe' }
# Refuse to start a second driver: two loops spawn double the H100 work and
# can publish an older generation over a newer one.
$running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'neural\.modal_loop' })
if ($running.Count -gt 0) {
    "refusing to launch: loop driver already running (pid $($running[0].ProcessId)); stop it first with $root\modal-loop.stop"
    exit 1
}
if (Test-Path "$root\modal-loop.stop") { Remove-Item "$root\modal-loop.stop" }
$args = @('-m', 'neural.modal_loop', $Init, "$Gen", "$K", "$Games", "$Steps", "$Batch", "$Lr", "$Window", "$MinNew", "$Sims", "$ArenaEvery", "$ArenaLag", $Shapes, "$TargetSims", "$TargetShare", "$Entropy", "$QSeed", "$ReplayFraction", $PolicyTarget, "$RootValueWeight", $ExactSubdir, "$UntilGen", "$ActionValueWeight")
# Start-Process joins that list with spaces and quotes nothing, so a value
# with a space in it - -Shapes '6x7c4chaos, 6x7c4classic' - reached the driver
# as two arguments, with every later one shifted by one, and an empty value
# stopped Start-Process itself. Such a value goes in double quotes as the C
# runtime reads them: a quote inside it escaped, and the backslashes before a
# quote doubled. The driver refuses what it cannot use, and its log says why.
$quoted = @($args | ForEach-Object {
    if ($_ -eq '' -or $_ -match '[\s"]') { '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' } else { $_ } })
$p = Start-Process -FilePath $python -ArgumentList $quoted -WorkingDirectory (Split-Path $PSScriptRoot -Parent) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\modal-loop.stdout" -RedirectStandardError "$root\modal-loop.stderr"
$p.PriorityClass = 'Idle'
# A venv's python.exe only redirects: the interpreter that runs the driver is
# its child, and a child it started before the line above kept Normal
# priority. One started later inherits Idle; one already there is set here.
$interpreters = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id) AND Name='python.exe'" | ForEach-Object {
    $child = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
    if ($child) { $child.PriorityClass = 'Idle'; "$($child.Id) $($child.PriorityClass)" } })
"loop driver pid $($p.Id) $($p.PriorityClass) (interpreter: $(if ($interpreters) { $interpreters -join ', ' } else { 'the same process' })) init=$Init gen=$Gen K=$K"
