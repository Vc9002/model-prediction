# S2 stale-line study: CORRECTED RERUN after the teamrankings clock fix (quick-261202-t3h)

Generated 2026-12-02T21:36:52-05:00. Research only. Numbers come from result.json beside this file.

## 1. What was wrong, and the fix

The teamrankings line history (ESPN provider 1002) labels each entry with a lineDate marked as UTC. For games starting from 2018-05-10T00:00Z that value runs late by the America/Los_Angeles UTC offset at the stamp (7 or 8 hours), so entries made well before tip looked as if they came after it, or closer to it. The import code now keeps the provider value as line_date_raw and stores the corrected time in line_date_utc. Games before the boundary are unchanged. Games from 2023-07-01 on fail closed (no time), because the offset was never checked there; the archive holds no movement for them.

- Archive before the fix (kept as espn_lines.pre_clockfix.jsonl): sha256 bacc1ed435e8948e42ca6f07bb304a6c253cb81526c20085df07153a5b5893d8
- Archive after the fix (espn_lines.jsonl): sha256 962ea0824cd323b617608490f22364185663afdd8508c3a475afe4f3979eb193

## 2. Standing of this rerun

This is a corrected rerun of a study whose outcomes were read on 2026-11-27. The pinned rule (nba-structure-rule-1, sha256 a46f84a644abbc02fc1797be9b0132330acc608d45195a6b41b44f7c63d53599, commit 349939c15a8bea38d9a98f52aa1a20183e74bf6b) names the stored stamps as lineDate UTC, so a run on corrected stamps sits outside that pre-registration. The 261127 verdicts stay on record as issued, computed on stamps that were wrong for games from 2018-05-10: S2 spread NO-GO, S2 total VALUE-CONFIRMED. This rerun issues no verdict of its own.

## 3. Reproduction of the original numbers

The same S2 block was first run on the pre-fix archive and compared field by field with structure_card.json (counts and per-season tables exactly, other numbers within 1e-12). Result: every field matched.

Inclusion: pre-fix archive, regular-season games 2016-17 to 2022-23 with teamrankings movement and both team ids 30 or below; 8,289 games; pushes excluded from n.

| test | n | first moves | pushes | hit rate | plain 95% | K_S-adjusted |
|---|---|---|---|---|---|---|
| S2 spread | 4,590 | 4,663 | 73 | 53.3% | [51.8%, 54.7%] | [51.7%, 54.9%] |
| S2 total | 7,371 | 7,451 | 80 | 54.4% | [53.3%, 55.5%] | [53.2%, 55.6%] |

## 4. Old and corrected results

Inclusion: regular-season games 2016-17 to 2022-23 with teamrankings movement and both team ids 30 or below; 8,289 games (old) and 8,289 (corrected); one first qualifying move per game and market; hit rate and intervals exclude pushes.

| measure | spread old | spread corrected | total old | total corrected |
|---|---|---|---|---|
| graded n (pushes excluded) | 4,590 | 5,263 | 7,371 | 7,919 |
| first moves | 4,663 | 5,346 | 7,451 | 8,001 |
| pushes | 73 | 83 | 80 | 82 |
| ET dates | 1,088 | 1,102 | 1,115 | 1,117 |
| hit rate | 53.3% | 53.5% | 54.4% | 54.4% |
| plain 95% interval | [51.8%, 54.7%] | [52.2%, 54.9%] | [53.3%, 55.5%] | [53.4%, 55.5%] |
| K_S-adjusted interval | [51.7%, 54.9%] | [52.1%, 55.0%] | [53.2%, 55.6%] | [53.3%, 55.6%] |
| K_S-adjusted lower bound | 51.67% | 52.05% | 53.23% | 53.27% |
| pinned bar | 52.25% | 52.25% | 52.25% | 52.25% |
| date-clustered standard error | 0.75 pts | 0.69 pts | 0.55 pts | 0.55 pts |
| minimum detectable effect | 2.22 pts | 2.06 pts | 1.63 pts | 1.64 pts |
| median first move size | 1 pts | 1 pts | 1 pts | 1 pts |
| median minutes before tip (graded) | 1,135 | 1,402 | 702 | 887 |

Inclusion: the graded rows of the table above, split by a property of the first move; descriptive only.

| market | split | old n | old hit | old plain 95% | corrected n | corrected hit | corrected plain 95% |
|---|---|---|---|---|---|---|---|
| spread | opening jump | 2,627 | 53.3% | [51.3%, 55.3%] | 2,648 | 53.3% | [51.4%, 55.2%] |
| spread | later move | 1,963 | 53.3% | [51.2%, 55.6%] | 2,615 | 53.8% | [51.8%, 55.6%] |
| spread | move up | 2,310 | 52.6% | [50.5%, 54.6%] | 2,627 | 53.1% | [51.2%, 55.0%] |
| spread | move down | 2,280 | 54.0% | [52.0%, 56.2%] | 2,636 | 53.9% | [52.0%, 55.8%] |
| total | opening jump | 4,066 | 53.9% | [52.5%, 55.4%] | 4,129 | 54.0% | [52.6%, 55.5%] |
| total | later move | 3,305 | 55.0% | [53.3%, 56.6%] | 3,790 | 54.9% | [53.3%, 56.5%] |
| total | move up | 3,482 | 54.5% | [52.8%, 56.1%] | 3,765 | 54.7% | [53.1%, 56.3%] |
| total | move down | 3,889 | 54.3% | [52.7%, 55.9%] | 4,154 | 54.2% | [52.7%, 55.8%] |

Inclusion: graded first moves by season (regular season only), pushes excluded.

| market | season | old n | old hit | corrected n | corrected hit |
|---|---|---|---|---|---|
| spread | 2016-17 | 746 | 50.4% | 746 | 50.4% |
| spread | 2017-18 | 751 | 51.1% | 751 | 51.1% |
| spread | 2018-19 | 536 | 56.5% | 659 | 55.1% |
| spread | 2019-20 | 493 | 52.3% | 630 | 53.5% |
| spread | 2020-21 | 552 | 54.7% | 698 | 54.1% |
| spread | 2021-22 | 705 | 54.8% | 849 | 55.8% |
| spread | 2022-23 | 807 | 54.1% | 930 | 54.4% |
| total | 2016-17 | 1,177 | 54.3% | 1,177 | 54.3% |
| total | 2017-18 | 1,183 | 52.6% | 1,183 | 52.6% |
| total | 2018-19 | 1,052 | 52.9% | 1,174 | 53.8% |
| total | 2019-20 | 868 | 54.3% | 1,024 | 53.6% |
| total | 2020-21 | 901 | 57.4% | 1,025 | 56.7% |
| total | 2021-22 | 1,078 | 54.1% | 1,159 | 54.1% |
| total | 2022-23 | 1,112 | 55.9% | 1,177 | 56.2% |

Inclusion: only the games whose first qualifying move exists on corrected stamps and did not on the old ones.

| market | added first moves | graded n | pushes | unjoinable | hit rate | plain 95% |
|---|---|---|---|---|---|---|
| spread | 683 | 673 | 10 | 0 | 55.3% | [51.2%, 59.3%] |
| total | 550 | 548 | 2 | 0 | 54.9% | [50.9%, 59.2%] |

Inclusion: corrected lead time (minutes from the first move's later entry to tip) of every first move in the time-shifted and added groups, pushes included; no outcome is involved.

| market | group | season | moves | 25th pct | median | 75th pct |
|---|---|---|---|---|---|---|
| spread | time shifted | all | 3,146 | 722 | 1,501 | 1,735 |
| spread | time shifted | 2018-19 | 548 | 1,370 | 1,692 | 1,755 |
| spread | time shifted | 2019-20 | 498 | 666 | 1,576 | 1,742 |
| spread | time shifted | 2020-21 | 554 | 619 | 732 | 1,383 |
| spread | time shifted | 2021-22 | 723 | 742 | 1,299 | 1,640 |
| spread | time shifted | 2022-23 | 823 | 1,146 | 1,602 | 1,802 |
| spread | added | all | 683 | 108 | 319 | 407 |
| spread | added | 2018-19 | 124 | 111 | 346 | 427 |
| spread | added | 2019-20 | 138 | 117 | 334 | 418 |
| spread | added | 2020-21 | 148 | 107 | 274 | 380 |
| spread | added | 2021-22 | 147 | 120 | 325 | 407 |
| spread | added | 2022-23 | 126 | 92 | 319 | 382 |
| total | time shifted | all | 5,062 | 662 | 882 | 1,662 |
| total | time shifted | 2018-19 | 1,058 | 663 | 1,611 | 1,731 |
| total | time shifted | 2019-20 | 875 | 644 | 1,022 | 1,692 |
| total | time shifted | 2020-21 | 911 | 605 | 700 | 1,258 |
| total | time shifted | 2021-22 | 1,090 | 669 | 828 | 1,402 |
| total | time shifted | 2022-23 | 1,128 | 742 | 970 | 1,612 |
| total | added | all | 550 | 226 | 352 | 440 |
| total | added | 2018-19 | 122 | 258 | 375 | 454 |
| total | added | 2019-20 | 157 | 233 | 346 | 442 |
| total | added | 2020-21 | 124 | 191 | 341 | 434 |
| total | added | 2021-22 | 82 | 275 | 368 | 443 |
| total | added | 2022-23 | 65 | 200 | 352 | 422 |

## 5. How the first moves changed

Inclusion: every game of the S2 universe (8,289) per market, first qualifying move on old against corrected stamps; compared before any outcome was attached.

| class | spread | total |
|---|---|---|
| both none | 2,943 | 288 |
| identical | 1,517 | 2,389 |
| time shifted | 3,146 | 5,062 |
| added | 683 | 550 |
| removed | 0 | 0 |
| replaced | 0 | 0 |
| shift as expected | 3,146 | 5,062 |
| shift unexpected | 0 | 0 |

Inclusion: time-shifted first moves only, by how much earlier the corrected time is.

| market | shift | first moves |
|---|---|---|
| spread | 420 min earlier | 1,026 |
| spread | 480 min earlier | 2,120 |
| total | 420 min earlier | 1,584 |
| total | 480 min earlier | 3,478 |

Why a first move can only persist at an earlier time or be newly added: the correction only moves stamps earlier. No daylight-saving fall-back changed the order of any series, so the entries that were usable before (at least 30 minutes before tip) stay usable, in the same order, at the front of the corrected usable series. The first qualifying pair found there is the same pair. Only a game with no qualifying pair in the old usable entries can gain one, from entries that previously looked too late.

Exceptions to that expectation: none.

Inclusion: cohort identity checks over the joined first moves of both runs.

| market | check | result | offending events |
|---|---|---|---|
| spread | seasons 2017 and 2018 give identical per-season n and hit rate | pass | none |
| spread | every event graded in old with a persisting move has an identical grade in new | pass | none |
| spread | new graded set equals old graded set plus added events, apart from removed or replaced events | pass | none |
| total | seasons 2017 and 2018 give identical per-season n and hit rate | pass | none |
| total | every event graded in old with a persisting move has an identical grade in new | pass | none |
| total | new graded set equals old graded set plus added events, apart from removed or replaced events | pass | none |

## 6. Archive migration

- 13,081 records, 8,889 with movement, 4,192 without movement kept byte for byte.
- Entries of games from the boundary on stamped more than 15 minutes after tip: 91,080 of 228,853 (39.80%) before, 23 (0.010%) after.
- Report only: negated last pre-tip spread line equal to the stored close spread in those games: 1,796 of 6,246 (28.8%) before, 3,601 of 6,287 (57.3%) after.
- Series reordered by a daylight-saving fall-back: 0.
- Entries left without a time (fail closed): 0.

Inclusion: every archive record with movement, by ESPN season_year, all season types.

| season | games shifted | stamps shifted | spread games with a pre-tip entry, before / after | total games with a pre-tip entry, before / after |
|---|---|---|---|---|
| 2016-17 | 0 | 0 | 1,309 / 1,309 | 1,309 / 1,309 |
| 2017-18 | 19 | 1,153 | 1,312 / 1,312 | 1,312 / 1,312 |
| 2018-19 | 1,312 | 52,163 | 1,310 / 1,312 | 1,309 / 1,312 |
| 2019-20 | 1,143 | 53,453 | 1,117 / 1,143 | 1,114 / 1,143 |
| 2020-21 | 1,170 | 47,027 | 1,157 / 1,170 | 1,142 / 1,169 |
| 2021-22 | 1,323 | 31,501 | 1,323 / 1,323 | 1,323 / 1,323 |
| 2022-23 | 1,320 | 43,556 | 1,320 / 1,320 | 1,320 / 1,320 |

## 7. 2017-18 post-season games moved by the boundary

19 games of ESPN season_year 2018 start at or after 2018-05-10T00:00Z. They sit outside the regular-season S2 universe and do not change S2.

Inclusion: every season_year 2018 record starting at or after the boundary; pre-tip entry counts before / after; last entry as provider stamp to corrected stamp.

| event | start | game | spread shifted | spread pre-tip | spread last entry | total shifted | total pre-tip | total last entry |
|---|---|---|---|---|---|---|---|---|
| 401031675 | 2018-05-10T00:00Z | Philadelphia 76ers at Boston Celtics | 69 | 59 / 69 | 2018-05-10T06:34Z to 2018-05-09T23:34Z | 40 | 32 / 40 | 2018-05-10T06:34Z to 2018-05-09T23:34Z |
| 401032840 | 2018-05-13T19:30Z | Cleveland Cavaliers at Boston Celtics | 31 | 14 / 29 | 2018-05-14T02:33Z to 2018-05-13T19:33Z | 39 | 22 / 37 | 2018-05-14T02:33Z to 2018-05-13T19:33Z |
| 401032761 | 2018-05-15T01:00Z | Golden State Warriors at Houston Rockets | 38 | 24 / 38 | 2018-05-15T06:33Z to 2018-05-14T23:33Z | 33 | 23 / 33 | 2018-05-15T06:23Z to 2018-05-14T23:23Z |
| 401032841 | 2018-05-16T00:30Z | Cleveland Cavaliers at Boston Celtics | 24 | 19 / 24 | 2018-05-16T06:03Z to 2018-05-15T23:03Z | 24 | 17 / 24 | 2018-05-16T06:44Z to 2018-05-15T23:44Z |
| 401032762 | 2018-05-17T01:00Z | Golden State Warriors at Houston Rockets | 27 | 16 / 27 | 2018-05-17T06:43Z to 2018-05-16T23:43Z | 25 | 14 / 25 | 2018-05-17T06:23Z to 2018-05-16T23:23Z |
| 401032842 | 2018-05-20T00:30Z | Boston Celtics at Cleveland Cavaliers | 19 | 10 / 19 | 2018-05-20T06:13Z to 2018-05-19T23:13Z | 23 | 17 / 23 | 2018-05-20T06:13Z to 2018-05-19T23:13Z |
| 401032763 | 2018-05-21T00:00Z | Houston Rockets at Golden State Warriors | 21 | 17 / 21 | 2018-05-21T06:13Z to 2018-05-20T23:13Z | 18 | 9 / 18 | 2018-05-21T05:43Z to 2018-05-20T22:43Z |
| 401032843 | 2018-05-22T00:30Z | Boston Celtics at Cleveland Cavaliers | 19 | 13 / 19 | 2018-05-22T06:22Z to 2018-05-21T23:22Z | 24 | 11 / 24 | 2018-05-22T06:22Z to 2018-05-21T23:22Z |
| 401032764 | 2018-05-23T01:00Z | Houston Rockets at Golden State Warriors | 35 | 23 / 35 | 2018-05-23T06:33Z to 2018-05-22T23:33Z | 30 | 14 / 30 | 2018-05-23T06:33Z to 2018-05-22T23:33Z |
| 401032844 | 2018-05-24T00:30Z | Cleveland Cavaliers at Boston Celtics | 25 | 17 / 25 | 2018-05-24T06:43Z to 2018-05-23T23:43Z | 12 | 5 / 12 | 2018-05-24T06:43Z to 2018-05-23T23:43Z |
| 401032765 | 2018-05-25T01:00Z | Golden State Warriors at Houston Rockets | 45 | 35 / 45 | 2018-05-25T06:43Z to 2018-05-24T23:43Z | 35 | 24 / 35 | 2018-05-25T06:43Z to 2018-05-24T23:43Z |
| 401032845 | 2018-05-26T00:30Z | Boston Celtics at Cleveland Cavaliers | 13 | 7 / 13 | 2018-05-26T05:53Z to 2018-05-25T22:53Z | 21 | 11 / 21 | 2018-05-26T06:33Z to 2018-05-25T23:33Z |
| 401032766 | 2018-05-27T01:00Z | Houston Rockets at Golden State Warriors | 34 | 21 / 34 | 2018-05-27T06:23Z to 2018-05-26T23:23Z | 20 | 11 / 20 | 2018-05-27T06:23Z to 2018-05-26T23:23Z |
| 401032846 | 2018-05-28T00:30Z | Cleveland Cavaliers at Boston Celtics | 33 | 22 / 33 | 2018-05-28T06:23Z to 2018-05-27T23:23Z | 21 | 10 / 21 | 2018-05-28T06:23Z to 2018-05-27T23:23Z |
| 401032767 | 2018-05-29T01:00Z | Golden State Warriors at Houston Rockets | 48 | 26 / 48 | 2018-05-29T06:42Z to 2018-05-28T23:42Z | 26 | 13 / 26 | 2018-05-29T06:42Z to 2018-05-28T23:42Z |
| 401034613 | 2018-06-01T01:00Z | Cleveland Cavaliers at Golden State Warriors | 46 | 37 / 46 | 2018-06-01T06:13Z to 2018-05-31T23:13Z | 31 | 21 / 31 | 2018-06-01T06:43Z to 2018-05-31T23:43Z |
| 401034614 | 2018-06-04T00:00Z | Cleveland Cavaliers at Golden State Warriors | 32 | 20 / 32 | 2018-06-04T06:43Z to 2018-06-03T23:43Z | 40 | 28 / 40 | 2018-06-04T06:43Z to 2018-06-03T23:43Z |
| 401034615 | 2018-06-07T01:00Z | Golden State Warriors at Cleveland Cavaliers | 40 | 31 / 40 | 2018-06-07T06:43Z to 2018-06-06T23:43Z | 17 | 9 / 17 | 2018-06-07T06:43Z to 2018-06-06T23:43Z |
| 401034616 | 2018-06-09T01:00Z | Golden State Warriors at Cleveland Cavaliers | 43 | 33 / 43 | 2018-06-09T06:43Z to 2018-06-08T23:43Z | 32 | 14 / 32 | 2018-06-09T06:23Z to 2018-06-08T23:23Z |

## 8. Documents still citing pre-fix values (left unedited)

Inclusion: candidate documents that contain the original S2 counts or hit rates, plus the manifest holding the old archive hash; nothing asserts that hash at run time.

| document | lines | what it cites |
|---|---|---|
| outputs/nba/lab_261127/structure_card.md | 12, 13, 18, 32 | pre-fix S2 figures |
| outputs/nba/lab_261127/structure_card.json | 726, 845 | pre-fix S2 figures |
| outputs/nba/nba_improvement_phase1_261127.md | 133, 134, 215, 216, 307 | pre-fix S2 figures |
| .planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/261127-3kr-SUMMARY.md | 40, 64, 84, 85 | pre-fix S2 figures |
| .planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/T3-NOTES.md | 54 | pre-fix S2 figures |
| docs/handoffs/HANDOFF.md | 67 | pre-fix S2 figures |
| outputs/nba/lab_261127/base_manifest.json | 108 | the pre-fix archive sha256 (now stale) |

## 9. What this does and does not say

This rerun measures how often the moved-toward side won at the pre-move line, on corrected stamps. It makes no claim about out-predicting the market, prices or trading, and proposes no execution.
