from model_prediction.features import nba_player_ratings as ratings
    InjuryReportIndex,
    parse_utc,
@pytest.fixture(autouse=True)
def _any_time_of_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits here are tiny; the 00:20-01:20 ET guard on real fits must not decide the result."""
    monkeypatch.setattr(pr.pf, "_blackout_guard", lambda: None)




@pytest.mark.skipif(
    not (pr.pf.BOX.exists() and pr.pf.INJURIES.exists() and pr.pf.ARTIFACT.exists()),
    reason="research data is untracked",
)
def test_a_report_published_after_tip_minus_60_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real reports: Detroit's listing of Jalen Duren changed in the last hour before tip."""
    event_id, day = "401584846", "2023-11-20"
    history = [g for g in load_box_games(pr.pf.BOX) if g.season_year == 2024 and g.date <= day]
    game = next(g for g in history if g.event_id == event_id)
    artifact = pr._artifact_inputs()  # any fitted inputs do; this test is about the report cutoff
    fits = pr.Fits(
        pr.MinutesModel.from_dict(artifact["minutes_model"]),
        {h: pr.BoxPrior.from_dict(artifact["box_prior"][str(int(h))]) for h in (pr.MARGIN_H, pr.TOTAL_H)},
    )
    full = pr.pf._injuries()._dates[day]

    def published_by(cut) -> InjuryReportIndex:
        def keep(items: list) -> list:
            return [i for i in items if parse_utc(i[0]) <= cut]

        teams = {name: keep(items) for name, items in full["teams"].items()}
        return InjuryReportIndex([{"game_date": day, "reports": keep(full["reports"]), "teams": teams}])

    def row(reports: InjuryReportIndex) -> dict:
        rows = pr.walk_seasons(history, {2024}, fits, pr._Reports(reports, None))
        return next(r for r in rows if r["event_id"] == event_id)

    tip = parse_utc(game.start_utc)
    used = row(pr._Reports(pr.pf._injuries(), None))
    assert used["injury_known"]
    assert used == row(published_by(tip - timedelta(minutes=60)))
    # Not vacuous: the later reports would have changed this row.
    monkeypatch.setattr(ratings, "DECISION_LEAD", timedelta(0))
    assert used != row(pr._Reports(pr.pf._injuries(), None))
