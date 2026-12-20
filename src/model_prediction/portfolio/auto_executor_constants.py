"""Static auto-buyer limits, whitelists and cycle constants (no state paths).

Mechanically split out of auto_executor.py; every name here is re-exported from
model_prediction.portfolio.auto_executor so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import re

DEFAULT_WHITELIST_MODELS: tuple[str, ...] = (
    # NBA: spread + moneyline. nba-moneyline-v9 was removed 2026-11-12 (placeholder
    # coefficients, rolled back from serving 2026-11-10, 4d5624ed). The serving
    # moneyline champion nba-elo-trend-lr-v5 (promoted 2026-11-13) is listed by
    # operator directive 2026-11-13 ("nba ml can stay in auto buyer"). Note: while
    # its registry evidence_status is historical_only, every NBA moneyline Main row
    # is a PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED paper call, which the decision gate
    # below rejects -- so this entry buys nothing until that flag changes.
    # nba-total-margin-v9 was removed 2026-11-13 (NBA totals pulled from this whitelist
    # path; ("nba", "total") is also blocked in DISABLED_AUTO_BUYER_SPORT_MARKETS). Since
    # 2026-11-25 paper cohorts may buy NBA totals, and since 2026-11-28 live cohorts too.
    # nba-spread-margin-v9 stays by operator directive 2026-11-13 ("keep nba
    # spread"), overriding the same-day loss-review pull (2W-7L in its 8-12% edge
    # bucket, calibration slope 0.19, under-dispersed vs the market line). That
    # evidence is still open; a market-relative replay is the next step.
    "nba-spread-margin-v9",
    "nba-elo-trend-lr-v5",
    # NFL (Latest Generation v7 Champions; NFL moneyline currently has no
    # active whitelisted champion -- nfl-elo-trend-lr-v4 is blacklisted below)
    "nfl-spread-structural-v7",
    # nfl-spread-structural-v7.2 (promoted 2026-11-23): v7 with the cover probability shrunk
    # (logit slope 0.378, fitted on validation by operator exception); v7 kept for older rows.
    "nfl-spread-structural-v7.2",
    "nfl-total-structural-v7",
    # nfl-total-structural-v7.1 (promoted 2026-11-23): v7 with the over probability shrunk
    # (logit slope 0.522); v7 stays listed so its open rows can still be bought.
    "nfl-total-structural-v7.1",
    # NCAAF: cfb-structural-v5 promoted 2026-11-13 (operator directive, Direct Model
    # Wiring policy). v4 no longer produces rows; it is not blacklisted. v5.2 (promoted
    # 2026-11-23) serves all three markets: v5 with totals shrunk to ~50%; v5 stays listed
    # for rows logged before the switch. The drawdown circuit breaker is keyed by model id,
    # so v5.2 starts with no quarantine history even though its spread/moneyline equal v5's.
    "cfb-structural-v5",
    "cfb-structural-v5.2",
    # WNBA (Dormant off-season)
    "wnba-elo-trend-lr-v4",
    "wnba-total-margin-v2",
    "wnba-spread-margin-v2",
    # MLB (Dormant off-season). mlb-structural-v10-frozen is blacklisted below
    # (pulled 2026-09-02 pending qualification review) -- not whitelisted here.
    "mlb-structural-runline-v4",
    "mlb-nrfi-v4",
    "mlb-nrfi-v3",
    "mlb-moneyline-v9-residual",
)

EXPLICIT_BLACKLIST_MODELS: tuple[str, ...] = (
    # CS / CS2 pulled per operator directive 2026-10-24 & 2026-11-08 audit (50 pushes, -0.1% ROI)
    "cs2-tiered-elo-v6",
    "cs2-spread-tiered-elo-v6",
    "cs2-total-tiered-elo-v6",
    # Esports decommissioned per operator audit 2026-11-08 (net -$24.23 across all esports, wide spreads, high push rate)
    "lol-tiered-elo-v6",
    "lol-spread-tiered-elo-v6",
    "lol-total-tiered-elo-v6",
    "lol-contextual-v7",
    "dota2-tiered-elo-v6",
    "dota2-spread-tiered-elo-v6",
    "dota2-total-tiered-elo-v6",
    "dota2-contextual-v7",
    "valorant-tiered-elo-v6",
    "valorant-spread-tiered-elo-v6",
    "valorant-total-tiered-elo-v6",
    "valorant-contextual-v7",
    "r6-contextual-v7",
    "rainbow_six-spread-tiered-elo-v6",
    "rainbow_six-total-tiered-elo-v6",
    # International Baseball decommissioned per operator audit 2026-11-08 (season ended, negative ROI, ESPN settlement friction)
    "kbo-baseball-v3",
    "npb-baseball-v3",
    # Prior model decommissions
    "measured-edge-totals-v3",  # MLB totals (degraded, negative CLV vs market close)
    "measured-edge-margin-v3",  # MLB run line (negative EV)
    "wnba-spread-margin-v1",  # Legacy WNBA spread (severe miscalibration)
    "wnba-total-margin-v1",  # Legacy WNBA totals (uncalibrated static SD)
    "nba-spread-margin-v1",  # Legacy NBA spread replaced by calibrated v2
    "nba-total-margin-v1",  # Legacy NBA totals replaced by calibrated v2
    "nba-spread-margin-v2",
    "nba-spread-margin-v3",
    "nba-spread-margin-v4",
    "nba-spread-margin-v5",
    "nba-total-margin-v2",
    "nba-total-margin-v3",
    "nba-total-margin-v4",
    "nba-total-margin-v5",
    "nba-elo-trend-lr-v4",
    "nfl-elo-trend-lr-v4",
    "nfl-spread-structural-v5",
    "nfl-total-structural-v5",
    "mlb-nrfi-v1",  # Legacy MLB NRFI
    "cfb-spread-v1",  # Legacy CFB spread (severe drift / degraded)
    "cfb-total-v1",  # CFB total (uncalibrated / degraded)
    "college-football-v1",  # Legacy CFB moneyline (uncalibrated favorite bias, -37.46U)
    # All MLB pulled 2026-09-02: mlb-elo-trend-lr-v8 shipped via operator
    # override despite qualified:false and a documented validation-Brier
    # regression vs its own incumbent (holdout number that promoted it was
    # exactly the "peeking at holdout" pattern docs/AGENTS.md warns against).
    # Live Auto-Buyer record confirmed it: 43% win rate / -$1.00 vs a claimed
    # 60.8% holdout hit rate. v7 also never cleared the qualification gate.
    # mlb-structural-v10-frozen and mlb-nrfi-v2 pulled alongside it pending
    # the same qualification review, not because they were shown bad live.
    "mlb-elo-trend-lr-v8",
    "mlb-structural-v10-frozen",
    "mlb-nrfi-v2",
    # Pulled 2026-09-07: same miscalibration signature as the MLB pull above.
    # Live Auto-Buyer record: 19 settled bets, 6W-13L (31.6% actual) against
    # a claimed average 60.3% win probability -- a 29-point overconfidence
    # gap. Realized P&L -$49.23.
    "soccer-poisson-dc-v1",
    # Esports underperformer pulled:
    "rainbow_six-tiered-elo-v6",  # 2W-8L (-68.1% ROI) in production ledgers
    # NCAAB decommissioned per operator directive 2026-11-09:
    "ncaab-spread-v8",
    "ncaab-spread-v6",
    "ncaab-spread-v7",
    "ncaab-moneyline-v7m",
    "ncaab-spread-v5",
    "ncaab-total-v6",
    "ncaab-total-v5",
    "ncaab-tempo-v4",
    "ncaab-tempo-v3",
    "ncaab-tempo-v2",
    "ncaab-tempo-v1",
    # Hockey / NHL decommissioned per operator directive 2026-11-09:
    "hockey-poisson-dc-v2",
    "hockey-poisson-dc-v1",
    # Darts decommissioned per operator directive 2026-11-09:
    "darts-markov-v2",
    "darts-markov-v1",
    # International Basketball decommissioned per operator directive 2026-11-09:
    "eurolg-tempo-v2",
    "eurolg-tempo-v1",
    "nbl-tempo-v2",
    "nbl-tempo-v1",
    # Legacy deprecated versions decommissioned in favor of latest champions:
    "nba-moneyline-v7",
    "nba-spread-margin-v7",
    "nba-total-margin-v7",
    "nba-spread-margin-v6",
    "nba-total-margin-v6",
    "nba-moneyline-v8",
    "nba-spread-margin-v8",
    "nba-total-margin-v8",
    "nfl-spread-structural-v6",
    "nfl-total-structural-v6",
    "cfb-structural-v3",
    "cfb-structural-v2",
)

AUTO_BUYER_MODES = frozenset({"paper", "live"})
DEFAULT_AUTO_BUYER_MODE = "paper"
EXECUTABLE_AUTO_BUYER_MARKET_TYPES = frozenset({"moneyline", "spread", "total", "nrfi"})
ESPORTS_LEAGUES = frozenset({"cs2", "lol", "dota2", "valorant", "r6", "rainbow_six", "cod", "ow", "rl"})

DEFAULT_AUTO_BUYER_UNIT_VALUE_USD = 0.50
DEFAULT_AUTO_BUYER_MAX_EDGE = 0.12
DEFAULT_MAX_DAILY_SPEND_UNITS = 50.0
DEFAULT_MAX_GAME_STAKE_UNITS = 5.0
DEFAULT_MAX_EVENT_LOOKAHEAD_HOURS = 24.0
DEFAULT_MAX_MODEL_AGE_MINUTES = 24 * 60
MAX_AUTO_BUYER_QUOTE_AGE_SECONDS = 300
MAX_SOURCE_QUOTE_AGE_SECONDS = 6 * 3600

# Paper trials that keep their own book inside the shared paper ledger. No other paper pass counts
# their fills for spend, loss stop, game exposure or dedup; a pass that can send real orders does.
NBA_ML_V6_PAPER_ORDER_PREFIX = "PAPER-NBA-ML-V6-"
ISOLATED_TRIAL_ORDER_PREFIXES = (NBA_ML_V6_PAPER_ORDER_PREFIX,)

INPUT_FLAG_FIELDS = ("input_qualified", "weather_inputs_verified")

# Models whose served probability is their own un-calibrated price, mapped to the one
# ``calibration_method`` their forecast writes for it. nba-anchor-v10 prices a Normal CDF around the
# sportsbook anchor with model weight 0 and tags it "anchor_normal"; nothing is fitted after the fact, so
# the live B7 gate reads that method as identity for this id only (any other method is still refused).
# Its payload ``model_probability_raw`` is also written empty, so for these ids the ledger column copy
# is accepted as the raw evidence when it equals the served value and a copy carries that method.
# nba-spread-v13 is the same case under "margin_normal": its forecast logger writes that label and
# applies no calibrator to the ensemble probability.
LIVE_SERVED_IS_RAW_METHODS: dict[str, str] = {
    "nba-anchor-v10": "anchor_normal",
    "nba-anchor-v12-spread": "anchor_normal",
    "nba-total-v14": "anchor_normal",
    "nba-spread-v13": "margin_normal",
}

# Ids the isolated NCAAB spread paper trial may name. ncaab-spread-v7 (2026-11-21) is the v6 artifact
# with the v7 margin engine; the trial's config file picks exactly one, and the buyer's whitelist
# (set to that one id by run_ncaab_spread_paper_trial) keeps the other out.
NCAAB_SPREAD_TRIAL_MODEL_IDS: tuple[str, ...] = (
    "ncaab-spread-v6",
    "ncaab-spread-v7",
    "ncaab-spread-v8",
    "ncaab-spread-v11",
)

# D-01 (operator, 2026-11-25): a live IOC remainder rests GOOD_TILL_DATE and expires this long before
# the event start, so nothing the buyer placed can rest into a live game.
LIVE_FALLBACK_EXPIRY_LEAD_SECONDS = 90
# No live order is started this close to the scheduled tip (2026-12-10, when the NBA spread buy moved to
# about 2 minutes out): a slow submit must not reach the exchange after the game has begun.
LIVE_MIN_SUBMIT_LEAD_SECONDS = 20
# B5: a live order is refused when the live ask has moved more than this from the ticket price.
LIVE_MAX_PRICE_DEVIATION = 0.02
# D-03 (operator, 2026-11-25): a live cohort buys only a pick whose model timestamp is at most this
# old. The global max_model_age_minutes (720) still governs paper and legacy passes.
LIVE_COHORT_MAX_MODEL_AGE_MINUTES = 180.0
# D-03 overnight extension (operator, 2026-11-25): a live row up to this old is still bought when no
# daily run that could have re-priced it has started since it was written. The last daily run was then
# 21:00 ET and tips run past midnight, so late tips otherwise never have a pick under 180 minutes.
LIVE_COHORT_OVERNIGHT_MAX_MODEL_AGE_MINUTES = 360.0
# Daily runs read per cycle: about two days of the 18-a-day schedule. The extension also requires a
# run at or before the pick, so a truncated history fails closed.
_DAILY_RUN_HISTORY_LIMIT = 40
# game_exposure key suffix for a pick's still-pending (unfilled) exposure; see _build_bought_index.
_PENDING_EXPOSURE_KEY_SUFFIX = "#pending"
# fallback_status values that need the operator's eye but leave the placed IOC itself intact.
_FALLBACK_ALARM_STATUSES = frozenset(
    {"rejected", "submit_unknown", "cancelled_unverified_gtd", "unverified_gtd_cancel_failed"}
)

# The slug a forecast row recorded as the market it priced against. Twin of
# dashboard/backtests.py::_RE_RECORDED_SLUG (kept in sync by hand: the dashboard imports this
# module, so it cannot be imported from here). Only this explicit token is bound into the
# executor's ticket-to-row check; the legacy "(slug)" forms are not contracts (NCAAF -home/-away
# suffixes, "anchor-blended").
_RECORDED_SLUG_RE = re.compile(r"\bmarket_slug=([a-z0-9_\-]+)")

# _request does not retry a 5xx, and the gateway answered 503 five times in the 2026-11-25 logs: one
# blip must not block a cycle's live buying and fail the run.
LIVE_CASH_CHECK_RETRY_DELAYS = (0.0, 1.0, 3.0)

# Who runs the live cohort pass (``live_pass_split``, auto_buyer_split.py):
#   full   one process does everything, as before the split. Takes auto_buyer_live.lock for the whole
#          cycle, because it writes the live ledger throughout.
#   paper  the split is in force and this caller is the full worker, the daily job or the dashboard:
#          no live pass, no live reconcile, no ledger-flag claim; only the live book's SETTLE, under the
#          live lock, because the live worker does not settle (about 30 s of exchange and ESPN calls).
#   live   the split is in force and this is the live worker, which already holds auto_buyer_live.lock:
#          reconcile, an open-picks-only read, the cash check, the live pass, the history rows and the
#          flag claim. No settle, no paper pass, no twins, no global pass.
CYCLE_ROLE_FULL = "full"
CYCLE_ROLE_PAPER = "paper"
CYCLE_ROLE_LIVE = "live"
# Wall clock handed to the live pass's slate capture in the live role: a 2-minute worker must not sit in
# a multi-minute market-data burst. A capture cut short keeps what it wrote (the files are append-only).
LIVE_ROLE_CAPTURE_MAX_SECONDS = 40.0
# The paper worker starts every 5 minutes and should finish inside 4 (operator, 2026-12-05). Each slate
# capture is capped, and no capture or quote refresh starts after the cycle's budget. This bounds the buy
# passes, not the run: settlement, the slate fetch, a request already in flight and the paper trials after
# the cycle have no deadline.
PAPER_ROLE_CAPTURE_MAX_SECONDS = 60.0
PAPER_ROLE_RUN_BUDGET_SECONDS = 200.0
MIN_SLATE_CAPTURE_SECONDS = 5.0


# Written by every live settle that ran to the end, whoever ran it. Separate from LIVE_SETTLE_CHORE,
# which also tells the buyer it may skip its own settle.
LIVE_SETTLE_OK_MARK = "live_settle_ok"
# Six chores runs: long enough that a coalesced or slow run never blocks a buy.
LIVE_SETTLE_STALE_SECONDS = 1800.0
# Written only by a settle that really ran. While the live book holds nothing open or pending the chores
# worker skips the 30 s exchange pass and refreshes the two marks above instead; this one tells it when a
# real pass is due again (credits, corrections and CLV backfill still ride on a real pass).
LIVE_SETTLE_FULL_MARK = "live_settle_full"
LIVE_SETTLE_IDLE_FULL_PASS_SECONDS = 1800.0

# An open row must be this much older than the newest open row of its slot to lose to it.
OLDER_ROW_MIN_GAP_SECONDS = 60.0
