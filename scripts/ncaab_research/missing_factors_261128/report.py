"""Render the operator document and the machine-readable factor list from the one logged read.

python report.py     # outputs/ncaab/ncaab_missing_factors_261128.md and outputs/ncaab/missing_factors_261128.json
"""

from __future__ import annotations

from typing import Any

import factors as fc
import mf_common as lc

FIX = {  # fixability once the factor is real: data status for the model builder
    "early_rating": "DATA EXISTS NOW (library n_min and the ratings are in the serving path; a faster early-season update is a model change)",
    "rest": "DATA EXISTS NOW (schedule)",
    "travel": "DATA EXISTS NOW (arena coordinates; home-team travel is always 0)",
    "altitude": "DATA EXISTS NOW (arena elevation)",
    "player_out": "PROXY ONLY (last-game absence). A real pre-tip injury / lineup source is NOT stored: NEEDS NEW DATA",
    "form": "DATA EXISTS NOW (earlier box scores)",
    "turnover": "DATA EXISTS NOW (earlier box scores + last season's player boxes)",
    "tempo": "DATA EXISTS NOW (earlier box scores)",
    "neutral": "DATA EXISTS NOW (ESPN schedule flag)",
    "density": "DATA EXISTS NOW (schedule)",
    "extreme": "DATA EXISTS NOW (the served mean itself; a model-range issue, not outside information)",
    "tier": "DATA EXISTS NOW (conference tier map)",
}
PLAIN = {
    "early_rating": "Early-season rating not settled",
    "rest": "Short rest or a big rest gap",
    "travel": "Long trip / time-zone change for the visitor",
    "altitude": "Altitude swing",
    "player_out": "A rotation player missing (injury / suspension proxy)",
    "form": "Team hotter or colder than its rating",
    "turnover": "Roster turnover (mostly new faces)",
    "tempo": "Pace clash",
    "neutral": "Neutral-site game",
    "density": "Congested schedule",
    "extreme": "Extreme prediction (model in its tails)",
    "tier": "Conference-tier mismatch",
}
# games with a final of 0-0 in the local player-box 'Final' records (box totals empty): invalid, disclosed, not re-read
DEFECT_NOTE = (
    "Three 2026-11-27 rows (Northeastern at Northwestern: spread and total; Penn State at Mississippi State: spread) "
    "were scored against a 0-0 'final': the local player-box files say Final but their point totals are empty. That is a "
    "data defect, not a result. It was found AFTER the one read, so the numbers below were not re-run; it moves at most "
    "one total big miss (the -147-point one, which is not a real miss) and no spread big miss, and every factor verdict "
    "is the same either way. The ledger's own grading of those games should be checked."
)


def case_line(c: dict[str, Any], mk: str, show: bool = True) -> str:
    unit = "total" if mk == "total" else "home margin"
    fh, fa = c["final_home_away"]
    bad = fh == 0 and fa == 0
    head = f"- **{c['game_day']}, {c['away']} at {c['home']}**: model expected a {unit} of {c['model_centre']:.1f}; "
    if bad:
        return head + "recorded final is 0-0, which is a data defect (see caveats), not a real miss."
    what = f"actual {c['actual']:+.0f}" if mk == "spread" else f"actual {c['actual']:.0f}"
    res = f"{head}{what} (final {fh:.0f}-{fa:.0f}, {c['error']:+.1f} from the model). "
    if c["reasons"] and show:
        return res + "Known before tip: " + "; ".join(c["reasons"][:3]) + "."
    return res + "Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold."


def ranked(res: dict[str, Any], mk: str) -> list[str]:
    f = res["markets"][mk]["factors"]
    return sorted(fc.FACTOR_IDS, key=lambda i: (-f[i]["n_big_flagged"], i))


def main() -> int:
    res = lc.read_json(lc.RESULT)
    mt, ms = res["markets"]["total"], res["markets"]["spread"]
    L: list[str] = []
    a = L.append
    a("# Why the NCAAB total and spread predictions missed big, and what the model did not know")
    a("")
    a(
        "Written for Vincent, 2026-11-28. Reasons, not numbers. Research only: nothing served, promoted, configured or "
        "bought was changed, and nothing new was fetched. Every fact below existed before the game (the library is cut at "
        "each decision time); anything else is marked POST-HOC."
    )
    a("")
    a("## The answer")
    a("")
    a(
        f"**None of the twelve pre-game factors we could check explains the big misses better than chance, for the total or "
        f"the spread.** Big miss here means the worst 15% of games by how far the actual result landed from the served "
        f"prediction: {mt['big_misses']} of {mt['games_scored']} games for the total (off by {mt['big_cut_points']:.0f} points or more) "
        f"and {ms['big_misses']} of {ms['games_scored']} games for the spread (off by {ms['big_cut_points']:.0f} points or more)."
    )
    a("")
    a(
        f"- **Most big misses look like ordinary game-to-game swings, not a missing fact.** The model itself says a game total "
        f"is uncertain by about 19 points and a margin by about 12; a miss of {mt['big_cut_points']:.0f} and {ms['big_cut_points']:.0f} points "
        f"is only about 1.2 and 1.5 times that. The misses fall both ways (total: {mt['big_higher']} higher than predicted, "
        f"{mt['big_lower']} lower; spread: {ms['big_higher']} and {ms['big_lower']}), so this is not one hidden bias."
    )
    a(
        f'- **"No knowable reason" cannot be counted honestly.** Only {mt["big_misses_no_flag"]} total and {ms["big_misses_no_flag"]} spread big '
        "misses had none of the twelve flags, but the flags are broad: about 94% of ordinary games carry at least one too "
        "(2.3 on average), and the big misses carry them at the same rate. A flag being present is not an explanation."
    )
    a(
        "- **The facts we are missing, not the ones we have, are the likely story.** Whether a starter was really out, a "
        "late scratch, a lineup or style change: none of that is stored before tip. That is the first thing to add."
    )
    a("")
    a("### Missing factors, ranked")
    a("")
    a(
        "**None is confirmed**: the statistical test (game-date clusters, Holm over 24 tests) found no factor more common "
        "among big misses than among ordinary games, so raw counts of big misses cannot rank them (the table below has the "
        "counts). The order here is how plausible each is and how fixable, so every item is a CANDIDATE for the model "
        "builder, with its confidence stated. "
        "Spread v7 has only 7 game dates, so every spread verdict is INSUFFICIENT-N by the pinned rule."
    )
    a("")
    order = sorted(
        fc.FACTOR_IDS,
        key=lambda i: -(mt["factors"][i]["n_big_flagged"] + ms["factors"][i]["n_big_flagged"]),
    )
    lead = {
        "player_out": (
            "**1. Who was actually playing (real availability).** The one thing we cannot see before tip is whether a "
            "starter or rotation player was out, was a late scratch, or was playing hurt. We only know whether a top-7 player "
            "missed the team's previous game, a weak stand-in; it was not more common in big misses. A big absence moves a "
            "game by several points and the model has nothing for it. Confidence the real thing matters: MEDIUM (it is the "
            "usual cause, but this proxy does not show it). Fix: NEEDS NEW DATA (a timestamped pre-tip injury / lineup feed)."
        ),
        "early_rating": (
            "**2. Ratings still mostly last year's.** Total: the less-experienced team had played two or fewer games in "
            "{te} of the {tb} big total misses, but also in about the same share of ordinary games, so it is not special. "
            "The model's early-season uncertainty may already cover it. Confidence: LOW. Fix: DATA EXISTS NOW "
            "(faster in-season rating updating, a model change)."
        ),
        "turnover": (
            "**3. Roster turnover.** Teams where almost no minutes come from last year's players: {tu_t} total and {tu_s} spread "
            "big misses; no more common than in ordinary games. Confidence: LOW. Fix: DATA EXISTS NOW."
        ),
        "rest": (
            "**4. Rest and travel.** A team on 0-1 days of rest or a 4-day rest gap, and the long-trip / time-zone cases: "
            "common in big misses ({re_t} total, {re_s} spread) but just as common in ordinary games. Confidence it matters "
            "here: LOW. Fix: DATA EXISTS NOW."
        ),
        "altitude": (
            "**5. Altitude home courts (small, POST-HOC lead).** Three of the ten largest total misses are Utah State and Air Force "
            "home games, all far OVER the predicted total (51, 43 and 43 points). Utah State's four home games in the cohort "
            "include two of them. The flag is not enriched overall ({al_t} of {tb} big total misses), so this is a lead from "
            "case notes, not a result. Confidence: LOW. Fix: DATA EXISTS NOW (elevation, plus a team-specific home-court or "
            "pace term)."
        ),
        "team_level": (
            "**6. Team-specific misses that repeat (POST-HOC lead).** The same teams show up in several big misses on the same "
            "side: Siena had 4 of its 6 totals as big misses, all higher than predicted; Tennessee Tech 2 of 4, both higher; Michigan "
            "2 of its 4 spread games, both far worse than predicted (it lost by 26 and 27 points at neutral-site tournament "
            "games where the model had it as the favourite by 11 and about even); Tennessee Volunteers 2 of 5 totals, both lower. This looks like a team playing differently from its "
            "rating (rating lag, a lineup or style change) rather than a one-night accident, but the repeats were counted after the "
            "read and not tested against chance. Confidence: LOW to MEDIUM. Fix: DATA EXISTS NOW (a faster team-specific "
            "residual update from the games already in the library)."
        ),
    }
    te = mt["factors"]["early_rating"]["n_big_flagged"]
    txt = {
        "te": te,
        "tb": mt["big_misses"],
        "tu_t": mt["factors"]["turnover"]["n_big_flagged"],
        "tu_s": ms["factors"]["turnover"]["n_big_flagged"],
        "re_t": mt["factors"]["rest"]["n_big_flagged"],
        "re_s": ms["factors"]["rest"]["n_big_flagged"],
        "al_t": mt["factors"]["altitude"]["n_big_flagged"],
    }
    for k in ("player_out", "early_rating", "turnover", "rest", "altitude", "team_level"):
        a(lead[k].format(**txt))
        a("")
    a(
        "**Checked and not it:** pace clash, hot/cold form, congested schedule, conference-tier mismatch, extreme predictions, "
        "neutral-site games (2 in 5 of the big spread misses, but half of ordinary games are neutral too). Each was no more "
        "common in big misses than elsewhere."
    )
    a("")
    a("**What no one could know:** the remainder. The very largest misses are blowouts and shootouts (a 26-point spread "
      "miss, a total 50 points over) where the cause is in the game itself: shooting, pace, garbage time. Those are class (c), "
      "randomness; with no stored in-game or pre-tip lineup data they cannot be sorted further.")  # fmt: skip
    a("")
    a("### Counts behind the ranking (games, not statistics)")
    a("")
    a(
        "| Factor | Total: big misses flagged / all big | Other games flagged | Spread: big flagged / all big | Other games flagged | Verdict (total / spread) |"
    )
    a("|---|---|---|---|---|---|")
    for i in order:
        t, s = mt["factors"][i], ms["factors"][i]
        a(
            f"| {PLAIN[i]} | {t['n_big_flagged']} / {t['n_big']} | {t['n_other_flagged']} / {t['n_other']} | "
            f"{s['n_big_flagged']} / {s['n_big']} | {s['n_other_flagged']} / {s['n_other']} | {t['verdict']} / {s['verdict']} |"
        )
    a("")
    a("## Case notes")
    a("")
    for mk, m, title in (("total", mt, "Total (v6)"), ("spread", ms, "Spread (v7)")):
        a(f"### {title}: the ten largest misses")
        a("")
        for c in m["top10"]:
            a(case_line(c, mk))
        a("")
        a(f"### {title}: examples per factor (largest misses carrying the fact)")
        a("")
        for i in ranked(res, mk):
            cs = m["cases"][i]
            if not cs:
                continue
            a(f"**{PLAIN[i]}** ({m['factors'][i]['n_big_flagged']} big misses)")
            for c in cs:
                if c["final_home_away"] == [0.0, 0.0]:
                    continue
                a(case_line(c, mk))
            a("")
        a(f"### {title}: big misses with no pre-game flag (UNKNOWABLE from what we hold)")
        a("")
        for c in m["no_flag_cases"]:
            a(case_line(c, mk))
        a("")
    a("## Data gaps (not testable from local data)")
    a("")
    for g in fc.DATA_GAPS:
        a(f"- **{g['name']}**: {g['why']}.")
    a("")
    a("## Caveats")
    a("")
    a(f"- {DEFECT_NOTE}")
    a(
        "- Two more games had conflicting local finals and one had none; they were excluded and are not scored."
    )
    a(
        "- The cohort is the last pre-tip served row per game, 2026-11-02 to 2026-11-27, every game with a local final (no quote, edge or D1 filter). Spread is v7 only (rows from 11-21: 7 game dates)."
    )
    a(
        "- The player-availability proxy is missing for games before about 11-12 (no earlier games to compare); those games are not flagged and not counted for that factor."
    )
    a(
        "- The two POST-HOC leads (altitude, repeating teams) came from reading the case notes after the pinned test; they are suggestions for the model builder, not findings."
    )
    a(
        "- Pinned before the read: the big-miss rule, the twelve flags, K = 24, the verdict rules. The addendum and its hash are in `scripts/ncaab_research/missing_factors_261128/`; the null-world check (20 worlds) and a positive control passed before the read; the one logged read is in `outputs/ncaab/missing_factors_261128/read_log.jsonl`."
    )
    a(
        "- Disclosure: before the pin this task's orientation printed ledger totals by model and one settled total row; no outcome had been joined to this study's frame. Earlier scope versions were withdrawn before any read."
    )
    lc.REPORT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

    # machine-readable list for the model builder
    out = {
        "id": "ncaab-missing-factors-261128",
        "pinned_addendum_sha256_lf": res["addendum_sha256"],
        "note": "all pinned factors are PIT-knowable (existed before the decision time); NONE reached 'EXPLAINS MORE THAN CHANCE'; "
        "treat as candidates, not findings. Spread verdicts are INSUFFICIENT-N (7 game dates).",
        "factors": [
            {
                "id": f["id"],
                "name": f["name"],
                "definition": f["definition"],
                "pit_knowable": True,
                "pit_source": f["pit_source"],
                "data_exists_locally": f["data_status"] in ("EXISTS", "PROXY ONLY"),
                "data_status": f["data_status"],
                "fixability": FIX[f["id"]],
                "big_misses_flagged": {
                    "total": [mt["factors"][f["id"]]["n_big_flagged"], mt["factors"][f["id"]]["n_big"]],
                    "spread": [ms["factors"][f["id"]]["n_big_flagged"], ms["factors"][f["id"]]["n_big"]],
                },
                "verdict": {
                    "total": mt["factors"][f["id"]]["verdict"],
                    "spread": ms["factors"][f["id"]]["verdict"],
                },
            }
            for f in fc.FACTORS
        ],
        "post_hoc_leads": [
            {
                "id": "team_level_residuals",
                "pit_knowable": True,
                "data_exists_locally": True,
                "note": "same teams repeat among big misses on one side (Siena, Tennessee Tech, Michigan, Tennessee); untested",
            },
            {
                "id": "altitude_home_courts",
                "pit_knowable": True,
                "data_exists_locally": True,
                "note": "Utah State and Air Force home totals far over; flag not enriched overall; untested",
            },
        ],
        "data_gaps": [{**g, "pit_knowable": True, "data_exists_locally": False} for g in fc.DATA_GAPS],
        "unknowable": "in-game randomness (shooting, pace, garbage time) once the above are controlled",
        "known_defects": [DEFECT_NOTE],
    }
    lc.write_json(lc.FACTORS_JSON, out)
    print("wrote", lc.REPORT, lc.FACTORS_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
