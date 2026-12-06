---
status: complete, not committed
date: 2026-12-05
---

# Small guards from docs/ROADMAP.md section 4

Operator ask: "whats left on roadmap, finsih through". Bounds kept: no real-money change, no promotion, no sealed
read, no running test touched, no instruction file edited.

Done (detail in `docs/DEBUG.md` 12-05, "Small guards"): torn quote line, paper quarantine money fields, dashboard
non-finite numbers, tennis settlement guard, silent markets socket warning, snapshot root for the two manual
Polymarket commands.

Not done: config key removal (changes the stamped config hash), account paging (money path), `validate-models` and
the rehearsal route (still read the checkout).

Verification: ruff clean; 219 tests (new file, buyer audit, restore wiring, focus sports, registry) and 8 selected
buyer tests passed; critical-reviewer pass with nits, then pass on the fixes. mypy on the touched modules reports
errors only on lines this work did not change.
