# CFBD as-published snapshots (runbook)

Quick task 261128-r5g. Research tooling only.

## Status

- Research only. Nothing reads the snapshots yet and no serving code changed.
- The job is built, tested with mocked HTTP and committed. It is NOT registered and has NEVER run against CFBD.
- Every CFBD prior the project holds today was fetched on 2026-11-21 and is revised data (`as_published_verified=False`). Only dated captures made going forward can be point-in-time. 2027 is the first season whose preseason priors can be clean.
- The job adds new files only. It edits no existing source file, no config, no scheduler worker and no existing task.

## What is stored

All paths come from `RuntimePaths.resolve(require_external_runtime=True)`. The job exits 2 if `MODEL_PREDICTION_RUNTIME_ROOT` is not set in the environment.

| Path (under `<runtime>/research/`) | Content |
|---|---|
| `cfbd_snapshots/<UTC date>/<endpoint>__year-<season>__<HHMMSS>Z__<sha12>.json` | the HTTP 200 body, byte for byte |
| `cfbd_snapshots/<UTC date>/....meta.json` | endpoint, season, params, key-free request URL, status, fetched_at_utc, sha256, bytes, rows |
| `cfbd_snapshots/manifest.jsonl` | append-only. One `fetch` row per HTTP attempt, one `run` row per run |
| `cfbd_snapshots/_last_run.json` | outcome of the latest run (replaced each run) |
| `cfbd_snapshots/_cooldown.json` | written after an HTTP 429, honoured by the next run |
| `college_data_api/cfbd_snapshot_calls.jsonl` | the job's own append-only call counter |

- Endpoints, each with `{"year": season}`: `ratings/sp`, `ratings/elo`, `ratings/fpi`, `ratings/srs`, `talent`, `player/returning`, `player/portal`. The last four of those with year were called before by `scripts/cfbd_backfill.py`; elo, fpi and srs with year were not. A non-200 from them is logged and is not fatal.
- Seasons: from August the current and the next season. From February to July the finished season and the upcoming one. `--seasons` overrides.
- `fetched_at_utc` is read after the response returned. The body file is created exclusively and never overwritten. An existing file with different bytes stops the run with exit 2 (`SNAPSHOT_INTEGRITY_ERROR`).
- An unchanged body (same endpoint, params and sha256) is not stored again. The fetch is still logged in the manifest, with `stored: false` and a `body_path` pointing at the body already stored.
- `_cooldown.json` and `_last_run.json` are the only files the job ever replaces. They are control state, not evidence.

## Budget

A run makes about 14 calls (7 endpoints, 2 seasons). Weekly that is about 60 a month.

The quota is shared with CollegeBasketballData on one account. The job enforces these gates before every request:

- Pooled monthly budget, default 300 (`--monthly-budget`): the job's own attempts this UTC month plus the CFBD calls other tools logged this month.
- Server floor, default 700 (`--quota-floor`): stop when the server-reported remaining calls are below it.
- Run cap, default 20 (`--max-calls-per-run`).
- One attempt per pair, no retry. HTTP 429 stops the run and sets a cooldown (the `Retry-After` seconds, else 24 hours).
- Any unreadable counter, quota file or manifest line stops the run with no request (exit 2).

How the pooled count is built, and why it is a floor:

- The job reserves a line in its own counter BEFORE each request, so a crash mid-request still counts.
- It reads, read-only, every `_calls.jsonl` (CFBDClient, one line per HTTP attempt) and every `_quota.json` (CFBDClient and CBBDClient) under `<repo>/data/research` and `<runtime>/research`. The files are found once per run and re-read before every request.
- The other tools do NOT write to the job's counter. CBBDClient keeps no per-call log. So CBBD calls, and any CFBD call made with no `_calls.jsonl`, are not counted. The pooled number is a floor, not an exact count.
- The server-reported remaining figure covers that gap. The newest reading this month wins (from `_quota.json` files and the job's own responses). A reading from a previous month is ignored, because the quota resets. The month boundary used is the UTC calendar month. Whether CFBD resets on the calendar month or on a billing date is not verified.
- On the first request of a month there may be no reading yet. The first response header then decides. After the first request, a run whose responses carry no quota header stops (`SERVER_REMAINING_UNKNOWN` or `QUOTA_HEADER_MISSING`).
- Exact pooling needs hooks in the existing clients. They are deferred (see below).

Tier fact. `_quota.json` showed 2,749 calls remaining on 2026-11-21 and 2,712 on 2026-11-27. That implies a limit of about 3,000, not the 1,000-call free tier. Do not assume a tier. The 300 budget and the 700 floor are self-imposed either way. The floor was set for the 1,000 tier (1,000 minus 300), so it is very conservative if the limit is really about 3,000.

Checked on 2026-11-28 against the real files, read only: 113 CFBD calls logged in November by other tools, newest server reading 2,712. A run today would pass the gates.

Operator caveats:

- `scripts/fetch_ncaab_cbbd.py` defaults to 250 calls per run. That alone can use up most of the 300 if CBBD calls were counted, and today they are only visible through the server figure.
- A missed weekly snapshot cannot be recovered later. The data is only as-published on the day it is fetched.
- One account only. Never add or rotate keys. CFBD terms forbid multiple or alias accounts.

## API key

- The variable is `CFBD_API_KEY`, read from the process environment only. The script never reads `.env`, and it checks that `MODEL_PREDICTION_RUNTIME_ROOT` is set in the environment first so the path resolver's own `.env` fallback is never reached.
- The key is sent only in the `Authorization` header. It is never logged, printed or written.
- The registration script embeds only the runtime root, never the key. The task action is stored in plain text in the task definition.
- Open question, not verified: whether a task registered with the S4U logon type sees a user environment variable. Make `CFBD_API_KEY` a persistent user environment variable and let the first triggered run answer it. If the variable is not visible the run exits 2 with `API_KEY_MISSING`, makes no request, and writes that reason to `_last_run.json`.
- Preflight in your own shell: `python scripts/cfbd_snapshot_priors.py check-key` (prints presence only, no request).

## Enable (operator only)

Nothing below has been run.

1. Run `python scripts/cfbd_snapshot_priors.py check-key`. It must print `key_present: true`.
2. Preview the registration. Without `-Enable` it prints what it would do and changes nothing:
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_cfbd_snapshot_task.ps1`
3. From an elevated shell, register it:
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_cfbd_snapshot_task.ps1 -Enable`
   This registers only `ModelPrediction-CfbdSnapshot`: weekly, Wednesday 05:40 local, S4U, priority 7 (BelowNormal), hidden, one hour limit, no overlapping runs. `-DayOfWeek` and `-At` change the slot. It never starts the task and never touches another task.
4. Trigger ONE run from Task Scheduler. It spends about 14 calls.
5. Run `python scripts/cfbd_snapshot_priors.py status`. Confirm `newest_ok_fetch_age_hours` is small and `latest_run` shows `exit_code` 0. This first run is the only test of the S4U environment question, because the job is deliberately outside `system_health` and otherwise fails silently.
6. Look again after the first unattended week.

Disable with `Disable-ScheduledTask -TaskName ModelPrediction-CfbdSnapshot` or unregister it.

Scheduling without a supervisor worker. The task runs `scripts/cfbd_snapshot_priors.py run` through `scripts/run_silent.vbs` and PowerShell. It is NOT a `run_supervisor` worker, so there is no `runs.db` row, no supervisor log and no `system_health` entry. The job's own signals are:

- `_last_run.json` and the `run` rows in the manifest.
- The `status` subcommand.
- A lock file (`<runtime>/locks/cfbd_snapshot.lock`). A concurrent run exits 75 with no request.

Exit codes of a run (also the exit code of the task):

| Code | Meaning |
|---|---|
| 0 | completed, or nothing due (every pair already fetched within 48 hours) |
| 2 | configuration or integrity failure, fail closed: missing key, runtime root not set, unreadable counter or manifest, counter behind manifest, auth refused (401/403), snapshot integrity error, unreadable cooldown |
| 3 | deliberate stop: pooled budget, server floor, run cap, cooldown active, HTTP 429, transport error, missing quota header |
| 75 | another run holds the lock |

The task action ends with `exit $LASTEXITCODE`. Without it `powershell -Command "& { ... }"` reports 0 after a failing native command (checked 2026-11-28 with a harmless `cmd /c exit 3`). So Task Scheduler's Last Run Result shows the real code. The existing `ModelPrediction-*` task actions in `register_windows_tasks.ps1` have no such line and were not changed; their Last Run Result therefore cannot show a failure. That is outside this task and is noted for the operator.

## Verify

- `python scripts/cfbd_snapshot_priors.py status` prints, with no request and no lock: pooled usage by month, budget left, last server remaining, the age in hours of the newest ok fetch, the latest run row and any cooldown.
- Tail the manifest: `Get-Content <runtime>\research\cfbd_snapshots\manifest.jsonl -Tail 20`.
- Check a body against its row: `Get-FileHash -Algorithm SHA256 <body file>` must equal the row's `sha256`.
- Read `_last_run.json` for the latest outcome.

## Point-in-time use

- A snapshot may feed a decision at time T only if `fetched_at_utc <= T`, compared as full UTC timestamps, never date to date.
- A preseason prior may use only snapshots fetched strictly before the season's first kickoff (Week 0 or Week 1). A snapshot taken after Week 1 starts must never be used for a preseason prior.
- `eligible_snapshot` in `scripts/cfbd_snapshot_priors.py` implements both rules.
- `fetched_at_utc` is the `observed_at_utc` of the snapshot.
- The revised 2014-2025 priors stay a labelled leak-risk variant.

## CFBD terms

Commercial use and private caching are allowed. Raw responses must not be redistributed, so never commit snapshots (the runtime tree is untracked). Scraping and excessive polling are prohibited.

## Deferred follow-ups

Each of these edits live source that scheduled production tasks run. Before any of them, check `runs.db` for started rows, then get an operator decision.

1. Client hooks so every CFBDClient and CBBDClient call feeds one pooled counter. This would make the pooled count exact instead of a floor.
2. A `run_supervisor` worker entry (a research registry kept out of `WORKERS`, so a research job cannot move the health verdict). This would give the job a `runs.db` row and a supervisor log.
3. `system_health` integration, if a visible health signal for the weekly job is wanted.
