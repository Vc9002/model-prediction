# daily_git_sync.ps1 -- nightly commit, push, PR and merge of the live working tree (operator ask 2026-12-11).
#
# Runs from Task Scheduler (ModelPrediction-GitSync, 23:30 local, registered by
# scripts/register_git_sync_task.ps1). What it does, in order:
#   1. Refuses to touch a repo mid-operation (merge, rebase, cherry-pick, detached HEAD, on main) and waits
#      out a held index.lock; another git user (a Claude session) may be committing.
#   2. Stages every tracked change, plus untracked files that pass the filter: no secrets, keys, databases,
#      ledgers, parquet/feature caches, backups, logs, or anything over -MaxUntrackedMB.
#   3. Aborts, restoring the index exactly as it found it, if the staged diff carries a credential: a known
#      token shape, a private key block, or any value from the repo's .env.
#   4. Commits through the pre-commit hook (ruff --fix may rewrite files, so one re-stage and retry; never
#      --no-verify), pushes the current branch with a plain push (never force).
#   5. Opens a PR from the current branch into main (or reuses the open one) and merges it with a merge
#      commit. A conflicting PR is left open and the run fails; nothing is forced.
#   6. If main then has the same tree as HEAD, fast-forwards the branch to main's merge commit (no file in
#      the working tree changes). If main holds code this tree lacks, it is left alone and logged: pulling
#      other work under the live auto-buyer is the operator's call, not this job's.
#
# It never checks out, switches branch, pulls, rebases, resets the working tree, or stashes: scheduled
# tasks and the live auto-buyer run from this working tree.
#
# Every run writes <runtime>\logs\git_sync\git_sync_<date>.log and last_run.json. Exit 0 = merged, nothing
# to do, or skipped because git was busy; exit 1 = needs a look (the PR, if any, stays open on GitHub).
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\daily_git_sync.ps1 [-DryRun]
param(
    [switch]$DryRun,
    [string]$RuntimeRoot = $env:MODEL_PREDICTION_RUNTIME_ROOT,
    [int]$MaxUntrackedMB = 5,
    [string]$BaseBranch = 'main'
)
# Native git/gh write progress to stderr; under 'Stop' Windows PowerShell 5.1 turns that into a terminating
# error. Every native call's exit code is checked by hand instead.
$ErrorActionPreference = 'Continue'
# Git prints UTF-8 paths (core.quotepath=off); 5.1 would otherwise decode them with the OEM code page.
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)

$Repo = Split-Path -Parent $PSScriptRoot
if (-not $RuntimeRoot) { $RuntimeRoot = Join-Path $Repo 'data' }
$RuntimeRoot = $RuntimeRoot.Trim()
$LogDir = Join-Path $RuntimeRoot 'logs\git_sync'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd'
$LogFile = Join-Path $LogDir "git_sync_$Stamp.log"
$StatusFile = Join-Path $LogDir 'last_run.json'

$script:Status = [ordered]@{
    started_at = (Get-Date).ToString('o')
    dry_run = [bool]$DryRun
    outcome = 'running'
    branch = $null
    commit = $null
    pr = $null
    message = $null
    skipped_untracked = @()
}

function Write-Log([string]$Text) {
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Text
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    Write-Output $line
}

function Save-Status {
    $script:Status.finished_at = (Get-Date).ToString('o')
    $script:Status | ConvertTo-Json -Depth 4 | Set-Content -Path $StatusFile -Encoding UTF8
}

function Finish([string]$Outcome, [string]$Message, [int]$Code) {
    $script:Status.outcome = $Outcome
    $script:Status.message = $Message
    Write-Log "$($Outcome.ToUpper()): $Message"
    Save-Status
    if ($script:Mutex) { try { $script:Mutex.ReleaseMutex() } catch { } }
    exit $Code
}

function Invoke-Git {
    $out = & git -C $Repo @args 2>&1 | ForEach-Object { "$_" }
    $script:GitExit = $LASTEXITCODE
    return @($out)
}

function Invoke-Gh {
    Push-Location $Repo
    try {
        $out = & gh @args 2>&1 | ForEach-Object { "$_" }
        $script:GhExit = $LASTEXITCODE
    } finally { Pop-Location }
    return @($out)
}

# Puts the index file back byte for byte as it was before this run staged anything (keeps intent-to-add
# entries and skip-worktree bits that a write-tree/read-tree round trip would drop). Only the index.
function Restore-Index {
    if ($script:IndexBackup -and (Test-Path $script:IndexBackup)) {
        Copy-Item -LiteralPath $script:IndexBackup -Destination (Join-Path $GitDir 'index') -Force
        Remove-Item -LiteralPath $script:IndexBackup -ErrorAction SilentlyContinue
        $script:IndexBackup = $null
        Write-Log 'index restored to its pre-run state'
    }
}

foreach ($tool in 'git', 'gh') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Finish 'failed' "$tool is not on PATH" 1 }
}

# One run at a time, whether started by the task or by hand.
$script:Mutex = New-Object System.Threading.Mutex($false, 'Local\ModelPrediction-GitSync')
if (-not $script:Mutex.WaitOne(0)) { $script:Mutex = $null; Finish 'skipped' 'another git sync run is in progress' 0 }

Write-Log "---- git sync start (repo $Repo, dry run: $([bool]$DryRun)) ----"

# --- 1. Is the repo in a state we may touch? ---------------------------------------------------------
$GitDir = (Invoke-Git rev-parse --absolute-git-dir) | Select-Object -First 1
if ($script:GitExit -ne 0) { Finish 'failed' "not a git repo: $Repo" 1 }
foreach ($marker in 'MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'BISECT_LOG') {
    if (Test-Path (Join-Path $GitDir $marker)) { Finish 'failed' "repo is mid-operation ($marker present); left untouched" 1 }
}
$waited = 0
while (Test-Path (Join-Path $GitDir 'index.lock')) {
    if ($waited -ge 600) { Finish 'skipped' 'index.lock held for 10 minutes (another git user); try again tomorrow' 0 }
    Start-Sleep -Seconds 15
    $waited += 15
}
$Branch = (Invoke-Git symbolic-ref --short -q HEAD) | Select-Object -First 1
if ($script:GitExit -ne 0 -or -not $Branch) { Finish 'failed' 'HEAD is detached; left untouched' 1 }
$script:Status.branch = $Branch
if ($Branch -eq $BaseBranch) { Finish 'failed' "working tree is on $BaseBranch itself; this job ships a feature branch into $BaseBranch" 1 }

Invoke-Git fetch origin --quiet | Out-Null
if ($script:GitExit -ne 0) { Finish 'failed' 'git fetch origin failed (network or credentials)' 1 }

# --- 2. Decide what to stage --------------------------------------------------------------------------
# Untracked paths that never go in, whatever .gitignore says. Rebuildable caches and runtime state stay
# local; secrets never leave the machine.
# Secret words are matched on the file name only, so a source file like token_bucket.py is not dropped
# while the module that imports it is committed.
$DenyPattern = '(?i)(^|/)\.env($|\.)|(^|/)\.venv/|(^|/)[^/]*(credential|secret|passw|apikey|api_key|private_key)[^/]*$|' +
    '(^|/)(\.netrc|_netrc|\.pypirc|\.npmrc|auth\.json|token\.json|tokens\.json)$|(^|/)id_(rsa|ed25519|ecdsa)|_key\.txt$|' +
    '\.(pem|key|pfx|p12|kdbx|cer|crt|ed25519|asc|gpg)$|\.(parquet|feather|arrow|db|sqlite|sqlite3|duckdb|xlsx|xls|jsonl|pkl|pickle|joblib|npy|npz|h5|zip|7z|gz|tar|bak|log|lock|tmp)$|' +
    '-(wal|shm|journal)$|\.bak-|(^|/)MP-merge-backup'
$MaxBytes = [int64]$MaxUntrackedMB * 1MB

$Untracked = @(Invoke-Git -c core.quotepath=off ls-files --others --exclude-standard)
if ($script:GitExit -ne 0) { Finish 'failed' 'could not list untracked files' 1 }
$AddUntracked = New-Object System.Collections.Generic.List[string]
$Skipped = New-Object System.Collections.Generic.List[string]
foreach ($path in $Untracked) {
    if (-not $path) { continue }
    $full = Join-Path $Repo $path
    if ($path -match $DenyPattern) { $Skipped.Add("$path (excluded type)"); continue }
    $item = Get-Item -LiteralPath $full -ErrorAction SilentlyContinue
    if ($item -and $item.Length -gt $MaxBytes) {
        $Skipped.Add(('{0} ({1:N1} MB, over {2} MB)' -f $path, ($item.Length / 1MB), $MaxUntrackedMB)); continue
    }
    $AddUntracked.Add($path)
}
$script:Status.skipped_untracked = @($Skipped)
if ($Skipped.Count -gt 0) { Write-Log "left untracked: $($Skipped.Count) file(s): $(($Skipped | Select-Object -First 20) -join '; ')" }

if ($DryRun) {
    $tracked = @(Invoke-Git -c core.quotepath=off status --porcelain --untracked-files=no)
    Write-Log "dry run: would stage $($tracked.Count) tracked change(s) and $($AddUntracked.Count) new file(s)"
    foreach ($p in ($AddUntracked | Select-Object -First 50)) { Write-Log "  new: $p" }
    $ahead = (Invoke-Git rev-list --count "origin/$BaseBranch..HEAD") | Select-Object -First 1
    Write-Log "dry run: $ahead local commit(s) not yet on origin/$BaseBranch"
    Finish 'dry_run' 'nothing was staged, committed or pushed' 0
}

# Invoke-Git folds stderr into its output, and git prints "warning: ... LF will be replaced by CRLF" there for any
# file written with LF endings; that line is not a path. Drop git's own diagnostics before counting (12-12 run failed on it).
$unmerged = @(Invoke-Git diff --name-only --diff-filter=U) | Where-Object { $_ -and $_ -notmatch '^(warning|error|fatal|hint):' }
if ($unmerged.Count -gt 0) { Finish 'failed' 'index has unmerged paths; left untouched' 1 }
$script:IndexBackup = Join-Path $env:TEMP "git_sync_index_$PID.bak"
Copy-Item -LiteralPath (Join-Path $GitDir 'index') -Destination $script:IndexBackup -Force

Invoke-Git add -u | Out-Null
if ($script:GitExit -ne 0) { Restore-Index; Finish 'failed' 'git add -u failed' 1 }
if ($AddUntracked.Count -gt 0) {
    $listFile = Join-Path $env:TEMP "git_sync_add_$PID.txt"
    [IO.File]::WriteAllText($listFile, (($AddUntracked -join "`0") + "`0"), (New-Object Text.UTF8Encoding($false)))
    Invoke-Git add "--pathspec-from-file=$listFile" --pathspec-file-nul | Out-Null
    $addExit = $script:GitExit
    Remove-Item $listFile -ErrorAction SilentlyContinue
    if ($addExit -ne 0) { Restore-Index; Finish 'failed' 'git add of new files failed' 1 }
}

# --- 3. Credential scan ------------------------------------------------------------------------------
# Scans the added lines of a diff: the staged changes before committing, and everything about to go to
# main before pushing (commits other sessions made but never pushed included).
function Test-Secrets([string[]]$DiffArgs) {
    $added = @(Invoke-Git diff --no-color -U0 --no-ext-diff @DiffArgs) | Where-Object { $_.StartsWith('+') -and -not $_.StartsWith('+++') }
    $shapes = @(
        '-----BEGIN [A-Z ]*PRIVATE KEY-----',
        'gh[pousr]_[A-Za-z0-9]{36}',
        'github_pat_[A-Za-z0-9_]{40,}',
        'sk-ant-[A-Za-z0-9_-]{20,}',
        'AKIA[0-9A-Z]{16}',
        'xox[abprs]-[A-Za-z0-9-]{10,}',
        '\d{8,10}:AA[A-Za-z0-9_-]{30,}'
    )
    foreach ($re in $shapes) {
        if ($added | Where-Object { $_ -cmatch $re } | Select-Object -First 1) { return "a credential-shaped string (pattern $re)" }
    }
    $envFile = Join-Path $Repo '.env'
    if (Test-Path $envFile) {
        foreach ($raw in Get-Content $envFile) {
            if ($raw -notmatch '^\s*(export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') { continue }
            $name = $Matches[2]
            $value = $Matches[3].Trim().Trim('"').Trim("'")
            # Only secret-bearing keys: plain settings such as the runtime root path appear all over the
            # repo and would block every night.
            if ($name -notmatch '(?i)KEY|SECRET|TOKEN|PASS|PRIVATE|AUTH|CRED|WEBHOOK|SIGN') { continue }
            if ($value.Length -lt 12) { continue }
            foreach ($line in $added) {
                if ($line.Contains($value)) { return "the value of .env key $name" }
            }
        }
    }
    $big = @()
    foreach ($p in @(Invoke-Git -c core.quotepath=off diff --name-only --diff-filter=AM @DiffArgs)) {
        $f = Get-Item -LiteralPath (Join-Path $Repo $p) -ErrorAction SilentlyContinue
        if ($f -and $f.Length -gt 50MB) { $big += $p }
    }
    if ($big.Count -gt 0) { return "file(s) over 50 MB: $($big -join ', ')" }
    return $null
}

# --- 4. Commit and push -------------------------------------------------------------------------------
Invoke-Git diff --cached --quiet | Out-Null
$HaveStaged = ($script:GitExit -ne 0)
if ($HaveStaged) {
    $hit = Test-Secrets @('--cached')
    if ($hit) { Restore-Index; Finish 'failed' "staged changes contain $hit; nothing committed" 1 }
    $before = @(Invoke-Git -c core.quotepath=off diff --name-only)

    $files = @(Invoke-Git -c core.quotepath=off diff --cached --name-only)
    $byArea = $files | ForEach-Object { ($_ -split '/')[0..([Math]::Min(1, ($_ -split '/').Count - 1))] -join '/' } |
        Group-Object | Sort-Object Count -Descending | Select-Object -First 12 |
        ForEach-Object { '- {0}: {1}' -f $_.Name, $_.Count }
    $subject = "Nightly sync $(Get-Date -Format 'yyyy-MM-dd'): $($files.Count) file(s) on $Branch"
    $msgFile = Join-Path $env:TEMP "git_sync_msg_$PID.txt"
    $body = @($subject, '', 'Automatic nightly commit of the live working tree (scripts/daily_git_sync.ps1).', '') + $byArea
    [IO.File]::WriteAllText($msgFile, ($body -join "`n") + "`n", (New-Object Text.UTF8Encoding($false)))

    $committed = $false
    foreach ($attempt in 1, 2) {
        $out = Invoke-Git commit -q -F $msgFile
        if ($script:GitExit -eq 0) { $committed = $true; break }
        Write-Log "commit attempt $attempt failed: $(($out | Select-Object -Last 15) -join ' | ')"
        # The ruff hook fixes files in place and fails the commit; stage its fixes and try once more.
        Invoke-Git add -u | Out-Null
        $hit = Test-Secrets @('--cached')
        if ($hit) { break }
    }
    Remove-Item $msgFile -ErrorAction SilentlyContinue
    if (-not $committed) {
        Restore-Index
        # The hook may have reformatted files in place; name them so nobody is surprised by the edits.
        $hookEdited = @(Invoke-Git -c core.quotepath=off diff --name-only) | Where-Object { $before -notcontains $_ }
        $note = 'nothing committed'
        if ($hookEdited.Count -gt 0) { $note += "; the ruff hook left fixes in the working tree in: $($hookEdited -join ', ')" }
        Finish 'failed' "commit failed twice (see the pre-commit output above); $note" 1
    }
    if ($script:IndexBackup) { Remove-Item -LiteralPath $script:IndexBackup -ErrorAction SilentlyContinue; $script:IndexBackup = $null }
    $sha = (Invoke-Git rev-parse --short HEAD) | Select-Object -First 1
    $script:Status.commit = $sha
    Write-Log "committed $sha ($($files.Count) file(s))"
} else {
    Write-Log 'no local changes to commit'
}

$ahead = [int]((Invoke-Git rev-list --count "origin/$BaseBranch..HEAD") | Select-Object -First 1)
if ($ahead -eq 0) {
    # Still keep the remote branch level with the local one if it lags (a plain fast-forward push).
    Invoke-Git push --quiet origin "HEAD:refs/heads/$Branch" | Out-Null
    Finish 'noop' "nothing new: $Branch has no commits that $BaseBranch lacks" 0
}

$hit = Test-Secrets @("origin/$BaseBranch...HEAD")
if ($hit) { Finish 'failed' "commits headed for $BaseBranch contain $hit; nothing pushed" 1 }

$out = Invoke-Git push --quiet origin "HEAD:refs/heads/$Branch"
if ($script:GitExit -ne 0) {
    Finish 'failed' "push of $Branch was rejected (the remote branch likely has commits this tree lacks); nothing forced. $(($out | Select-Object -Last 5) -join ' | ')" 1
}
Write-Log "pushed $Branch ($ahead commit(s) ahead of $BaseBranch)"

# --- 5. PR into main and merge ------------------------------------------------------------------------
$prJson = (Invoke-Gh pr list --head $Branch --base $BaseBranch --state open --json 'number,url' --limit 1) -join ''
if ($script:GhExit -ne 0) { Finish 'failed' "gh pr list failed: $prJson" 1 }
$pr = @($prJson | ConvertFrom-Json) | Select-Object -First 1
if (-not $pr) {
    $prTitle = "Nightly sync $(Get-Date -Format 'yyyy-MM-dd'): $Branch into $BaseBranch"
    $prBody = @(
        '<!-- claude-projects-attribution: {"github_login":"Vc9002"} -->',
        "_Requested by **Vincent** $([char]0x00B7) [project thread](https://claude.ai/code/project/chan_015p769jjXJ511XVXNFRj8mH?thread=cmsg_015p769jjXJ511XVXNFRj8mHSQrnbUykyEC9S2sZ97HoKY)_",
        '',
        "Automatic nightly PR from the live working tree ($Branch), opened and merged by ``scripts/daily_git_sync.ps1``.",
        '',
        "It carries $ahead commit(s) that $BaseBranch lacks. Untracked caches, runtime data and secrets are filtered out before committing.",
        '',
        "$([char]::ConvertFromUtf32(0x1F916)) Generated with [Claude Code](https://claude.com/claude-code)"
    ) -join "`n"
    $bodyFile = Join-Path $env:TEMP "git_sync_pr_$PID.md"
    [IO.File]::WriteAllText($bodyFile, $prBody, (New-Object Text.UTF8Encoding($false)))
    $created = Invoke-Gh pr create --base $BaseBranch --head $Branch --title $prTitle --body-file $bodyFile
    Remove-Item $bodyFile -ErrorAction SilentlyContinue
    if ($script:GhExit -ne 0) { Finish 'failed' "gh pr create failed: $($created -join ' ')" 1 }
    $prJson = (Invoke-Gh pr list --head $Branch --base $BaseBranch --state open --json 'number,url' --limit 1) -join ''
    $pr = @($prJson | ConvertFrom-Json) | Select-Object -First 1
    if (-not $pr) { Finish 'failed' 'PR was created but could not be read back' 1 }
    Invoke-Gh pr edit $pr.number --add-assignee Vc9002 | Out-Null
    Write-Log "opened PR #$($pr.number) $($pr.url)"
} else {
    Write-Log "reusing open PR #$($pr.number) $($pr.url)"
}
$script:Status.pr = $pr.url

# GitHub computes mergeability in the background; it reads UNKNOWN for a little while after a push.
$mergeable = 'UNKNOWN'
for ($i = 0; $i -lt 24; $i++) {
    $state = (Invoke-Gh pr view $pr.number --json 'mergeable,mergeStateStatus') -join '' | ConvertFrom-Json
    $mergeable = $state.mergeable
    if ($mergeable -ne 'UNKNOWN') { break }
    Start-Sleep -Seconds 5
}
if ($mergeable -ne 'MERGEABLE') {
    Finish 'failed' "PR #$($pr.number) is not mergeable ($mergeable); left open for a look: $($pr.url)" 1
}

$out = Invoke-Gh pr merge $pr.number --merge
if ($script:GhExit -ne 0) { Finish 'failed' "merge of PR #$($pr.number) failed: $(($out | Select-Object -Last 5) -join ' | '); left open: $($pr.url)" 1 }
Write-Log "merged PR #$($pr.number)"

# --- 6. Bring the branch level with main when that changes no file ----------------------------------
Invoke-Git fetch origin --quiet | Out-Null
if ($script:GitExit -ne 0) { Finish 'merged' "PR #$($pr.number) merged: $($pr.url) (post-merge fetch failed, branch not fast-forwarded tonight)" 0 }
Invoke-Git diff --quiet HEAD "origin/$BaseBranch" -- | Out-Null
if ($script:GitExit -eq 0) {
    $out = Invoke-Git merge --ff-only --quiet "origin/$BaseBranch"
    if ($script:GitExit -eq 0) {
        Invoke-Git push --quiet origin "HEAD:refs/heads/$Branch" | Out-Null
        Write-Log "fast-forwarded $Branch to origin/$BaseBranch (same tree, no file changed)"
    } else {
        Write-Log "could not fast-forward $Branch to origin/${BaseBranch}: $(($out | Select-Object -Last 3) -join ' | ')"
    }
} else {
    $behind = (Invoke-Git rev-list --count "HEAD..origin/$BaseBranch") | Select-Object -First 1
    Write-Log "note: origin/$BaseBranch has code this working tree lacks ($behind commit(s)); not pulled, by design"
}

Finish 'merged' "PR #$($pr.number) merged: $($pr.url)" 0
