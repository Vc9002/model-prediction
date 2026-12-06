# Quick 261128-ncaab-newdata: NCAAB pre-game data capture

status: complete (research only; nothing in src, config, ledgers, calibrators or served state changed; nothing scheduled)

## Result

ESPN has no men's college basketball injury feeds (empty; snapshot of 232 teams / 3,572 players). Captured with point-in-time
rules: AP/Coaches poll history (release time, not week stamp), coach history (end-of-season value usable only for the next
season), rosters (2026-27 roster is a snapshot only from 2026-11-28, static join is non-strict PIT), previous-game starters and
referee crews (valid for the next game only). The capture feeds the ncaab-atlas "D3" sensitivity arm; the comparison on the
same 2026-27 settled games showed all differences inside noise (PROVISIONAL, Holm p = 1.0).

## Files

Code scripts/ncaab_research/data_261128/, tests tests/research/test_ncaab_newdata_261128.py, doc
outputs/ncaab/ncaab_new_data_261128.md, evidence outputs/ncaab/new_data_261128/, data (git-ignored)
data/research/ncaab_market/new_261128/.
