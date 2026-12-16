"""Isolated NBA accuracy research. See README.md for point-in-time packet contracts."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import expit, logit, ndtr
from sklearn.linear_model import LogisticRegression

ET = ZoneInfo("America/New_York")
BASE = {
    "winner": "nba-ml-v13",
    "total": "v14_hgbr",
}
EPS = 1e-9
# Frozen into the winner spec; produce_packets.main_spread() is the implementation.
SPREAD_RULE = (
    "Polymarket US spread records for the game's ET date, observed at or before tip - 60 min, "
    "no older than 6 h before that cutoff, market open, not marked timestamp-invalid, with a resolvable "
    "team, line, long midpoint, and long bid and ask no more than 0.10 apart. Decline if none remain. "
    "Keep the latest record per market_slug. "
    "Among records within 15 min of the newest, take the long midpoint nearest 0.50 (distance rounded "
    "to 6 decimals); break ties by "
    "smaller |line|, then market_slug. Home-margin line = +line if the long team is away, -line if home."
)
# Fixed location: a caller-chosen claim path would let a refit read the same holdout again.
CLAIMS = Path(__file__).resolve().parent / "holdout_reads"


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("Timestamp requires an offset")
    return parsed.astimezone(UTC)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, value):
    path = Path(path)
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(data)


def number(value):
    return type(value) in (int, float) and np.isfinite(value)


def slate(rows):
    ordered = sorted(rows, key=lambda row: (timestamp(row["tip"]), row["id"]))
    ids = {row["id"] for row in ordered}
    if len(ids) != len(ordered):
        raise ValueError("Duplicate event ID")
    return ordered


def day(when):
    return when.astimezone(ET).date()


def cutoff(row):
    return timestamp(row["tip"]) - timedelta(hours=1)


def timely(packet, decision):
    return packet and all(
        packet.get(key) and timestamp(packet[key]) <= decision
        for key in ("published", "observed")
    ) and timestamp(packet["published"]) <= timestamp(packet["observed"])


def base(row, model, digest):
    packet = row.get(model)
    if (
        not timely(packet, cutoff(row))
        or packet.get("version") != BASE[model]
        or packet.get("artifact_sha256") != digest
        or not number(packet.get("point"))
    ):
        return None
    if model == "winner" and not (
        number(packet.get("probability")) and 0 < packet["probability"] < 1
    ):
        return None
    return packet


def line(row, key):
    decision = cutoff(row)
    eligible = [
        quote for quote in row.get(key, [])
        if timely(quote, decision)
        and quote.get("tip") == row["tip"]
        and quote.get("home") == row["home"]
        and quote.get("away") == row["away"]
        and number(quote.get("line"))
    ]
    if not eligible:
        return None
    # Published first: a late fetch of an older market state must not outrank a newer line.
    def recency(quote):
        return timestamp(quote["published"]), timestamp(quote["observed"])

    latest = max(map(recency, eligible))
    # Freshness is checked after ranking: filtering first would let a superseded line win.
    if latest[1] < decision - timedelta(hours=6):
        return None
    values = {quote["line"] for quote in eligible if recency(quote) == latest}
    return values.pop() if len(values) == 1 else None


def result(row, model):
    final = row.get("final") or {}
    value = final.get("margin" if model == "winner" else "total")
    if number(value) and final.get("observed") and timestamp(final["observed"]) > timestamp(row["tip"]):
        return value
    return None


def misses(row, history, digest, lookback):
    decision = cutoff(row)
    game_day = day(timestamp(row["tip"]))
    earliest = game_day - timedelta(days=lookback)
    errors = []
    for prior in history:
        prior_day = day(timestamp(prior["tip"]))
        if prior["id"] == row["id"] or not earliest <= prior_day < game_day:
            continue
        actual = result(prior, "total")
        if actual is None or timestamp(prior["final"]["observed"]) >= decision:
            continue
        raw = base(prior, "total", digest)
        if raw is not None:
            errors.append(raw["point"] - actual)
    return errors


def winner_features(raw, spread, weight):
    margin = raw["point"] + weight * (spread - raw["point"])
    return margin, [margin, logit(raw["probability"])]


def predict(row, history, spec):
    model, digest = spec["model"], spec["base_sha256"]
    raw = base(row, model, digest)
    quote = line(row, "spread" if model == "winner" else "total_line")
    out = {"id": row["id"], "tip": row["tip"], "cutoff": cutoff(row).isoformat(), "status": "NO_CALL"}
    if raw is None:
        return out | {"reason": "missing_timely_base"}
    out["base_point"] = raw["point"]
    if model == "winner":
        out["base_probability"] = raw["probability"]
        if quote is None:
            return out | {"reason": "missing_timely_spread"}
        margin, x = winner_features(raw, quote, spec["weight"])
        probability = float(expit(spec["intercept"] + np.dot(spec["coefficients"], x)))
        return out | {"status": "PREDICTION", "point": margin, "probability": probability}
    errors = misses(row, history, digest, spec["lookback"])
    if len(errors) < spec["min_history"]:
        return out | {"reason": "insufficient_prior_finals"}
    total = raw["point"] - spec["fraction"] * float(np.mean(errors))
    if quote is not None:
        out |= {
            "line": quote,
            "base_probability": float(ndtr((raw["point"] - quote) / spec["sigma"])),
            "probability": float(ndtr((total - quote) / spec["sigma"])),
        }
    return out | {"status": "PREDICTION", "point": total}


def metrics(rows, history, spec):
    model = spec["model"]
    points = []
    binary = []
    pushes = 0
    for row in rows:
        guess = predict(row, history, spec)
        actual = result(row, model)
        if guess["status"] != "PREDICTION" or actual is None:
            continue
        points.append((guess["base_point"] - actual, guess["point"] - actual))
        threshold = 0 if model == "winner" else guess.get("line")
        if threshold is None:
            continue
        if actual == threshold:
            pushes += 1
            continue
        binary.append((guess["base_probability"], guess["probability"], actual > threshold))
    out = {"slate": len(rows), "paired": len(points), "binary": len(binary), "pushes": pushes}
    for index, label in enumerate(("base", "candidate")):
        values = {}
        if points:
            errors = np.asarray(points)[:, index]
            values |= {"mae": float(np.mean(abs(errors))), "bias": float(np.mean(errors))}
        if binary:
            data = np.asarray(binary)
            p, y = np.clip(data[:, index], EPS, 1 - EPS), data[:, 2]
            bins = []
            for k in range(10):
                mask = (p >= k / 10) & (p < (k + 1) / 10)
                if mask.any():
                    bins.append({"bin": k, "n": int(mask.sum()),
                                 "forecast_pct": float(100 * p[mask].mean()),
                                 "observed_pct": float(100 * y[mask].mean())})
            values |= {
                "correct_pct": float(100 * np.mean((p >= .5) == y)),
                "brier": float(np.mean((p - y) ** 2)),
                "log_loss": float(np.mean(-y * np.log(p) - (1 - y) * np.log1p(-p))),
                "ece_pct": sum(b["n"] * abs(b["forecast_pct"] - b["observed_pct"])
                               for b in bins) / len(p),
                "calibration": bins,
            }
        out[label] = values
    return out


def fit(train, validation, model, digest):
    first_validation_cutoff = cutoff(validation[0])
    training = [row for row in train if result(row, model) is not None
                and timestamp(row["final"]["observed"]) < first_validation_cutoff]
    common = {"model": model, "base_sha256": digest}
    choices = []
    if model == "winner":
        eligible = []
        for row in training:
            raw, quote, actual = base(row, model, digest), line(row, "spread"), result(row, model)
            if raw is not None and quote is not None and actual not in (None, 0):
                eligible.append((raw, quote, actual > 0))
        y = [actual for _, _, actual in eligible]
        if len(eligible) < 30 or len(set(y)) != 2:
            raise ValueError(f"Only {len(eligible)} eligible winner training rows or one outcome class")
        for weight in (0., .25, .5, .75, 1.):
            x = [winner_features(raw, quote, weight)[1] for raw, quote, _ in eligible]
            classifier = LogisticRegression(C=1.).fit(x, y)
            choices.append(common | {"weight": weight, "intercept": float(classifier.intercept_[0]),
                                     "coefficients": classifier.coef_[0].tolist()})
    else:
        errors = []
        for row in training:
            raw, actual = base(row, model, digest), result(row, model)
            if raw is not None and actual is not None:
                errors.append(raw["point"] - actual)
        if len(errors) < 30 or np.std(errors, ddof=1) <= 0:
            raise ValueError("Insufficient train residuals for total dispersion")
        sigma = float(np.std(errors, ddof=1))
        # No 7-day window: the All-Star break would empty it and fail prospective coverage.
        for lookback in (14, 28):
            for fraction in (0., .25, .5, .75, 1.):
                choices.append(common | {"lookback": lookback, "fraction": fraction,
                                         "sigma": sigma, "min_history": 20})
    # Use the full validation slate for every tuning choice to prevent coverage-based selection.
    scores = []
    for spec in choices:
        summary = metrics(validation, train + validation, spec)
        primary = "brier" if model == "winner" else "mae"
        if summary["paired"] == len(validation) and primary in summary["candidate"]:
            scores.append((summary["candidate"][primary], spec, summary))
    if not scores:
        raise ValueError("No candidate has complete paired validation coverage")
    _, spec, summary = min(scores, key=lambda item: item[0])
    return spec | {"validation": summary}


def chronology(earlier, later):
    if not earlier or not later or day(timestamp(earlier[-1]["tip"])) >= day(timestamp(later[0]["tip"])):
        raise ValueError("Splits must be nonempty, chronological and separated by whole ET dates")
    if {row["id"] for row in earlier}.intersection(row["id"] for row in later):
        raise ValueError("Event ID appears in multiple splits")


def verify_spec(path, digest):
    if sha(path) != digest:
        raise ValueError("Frozen spec SHA-256 mismatch")
    spec = read(path)
    if sha(__file__) != spec["code_sha256"]:
        raise ValueError("Research code SHA-256 mismatch")
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fitting = sub.add_parser("fit")
    for key in ("train", "validation", "out", "base-artifact", "holdout-sha256"):
        fitting.add_argument("--" + key, required=True)
    fitting.add_argument("--holdout-out", required=True)
    fitting.add_argument("--model", choices=BASE, required=True)
    fitting.add_argument("--holdout-count", type=int, required=True)
    replay = sub.add_parser("read-holdout")
    forecast = sub.add_parser("predict-date")
    for cmd in (replay, forecast):
        cmd.add_argument("--spec", required=True)
        cmd.add_argument("--spec-sha256", required=True)
    for key in ("train", "validation", "holdout"):
        replay.add_argument("--" + key, required=True)
    for key in ("date", "slate", "runtime-root"):
        forecast.add_argument("--" + key, required=True)
    forecast.add_argument("--history")
    args = parser.parse_args()
    if args.command == "fit":
        train, val = slate(read(args.train)), slate(read(args.validation))
        chronology(train, val)
        n = len(train) + len(val) + args.holdout_count
        if n <= 0 or any(abs(count / n - target) > .02 for count, target in
                         zip((len(train), len(val), args.holdout_count), (.6, .2, .2))):
            raise ValueError("Expected a 60/20/20 chronological split, with whole-date rounding")
        producer_sha = sha(Path(__file__).with_name("produce_packets.py"))
        packets = read(Path(args.train).with_name(f"{args.model}-manifest.json"))
        hashes = {"train": sha(args.train), "validation": sha(args.validation), "holdout": args.holdout_sha256}
        if packets["producer_sha256"] != producer_sha or hashes != {
            name: part["sha256"] for name, part in packets["splits"].items()
        }:
            raise ValueError("Packets do not match their manifest or the current producer")
        freeze = datetime(2026, 12, 31, 12, tzinfo=ET)
        if datetime.now(UTC) >= freeze:
            raise ValueError("Freeze deadline has passed")
        spec = fit(train, val, args.model, sha(args.base_artifact))
        if args.model == "winner":
            spec["spread_rule"] = SPREAD_RULE
        spec |= {"code_sha256": sha(__file__),
                 "producer_sha256": producer_sha,
                 "train_sha256": sha(args.train),
                 "validation_sha256": sha(args.validation), "holdout_sha256": args.holdout_sha256,
                 "holdout_count": args.holdout_count, "frozen_at": datetime.now(UTC).isoformat(),
                 "holdout_out": str(Path(args.holdout_out).resolve()),
                 "prospective_start": freeze.isoformat(), "lead_minutes": 60, "issue_minutes": 15}
        write_once(args.out, spec)
        print(sha(args.out))
        return
    spec = verify_spec(args.spec, args.spec_sha256)
    if args.command == "read-holdout":
        for key in ("train", "validation", "holdout"):
            if sha(getattr(args, key)) != spec[key + "_sha256"]:
                raise ValueError(f"{key} SHA-256 mismatch")
        val, holdout = slate(read(args.validation)), slate(read(args.holdout))
        train = slate(read(args.train))
        chronology(train + val, holdout)
        if len(holdout) != spec["holdout_count"]:
            raise ValueError("Holdout count mismatch")
        # Claim the read before computing any metrics, even if evaluation subsequently fails.
        ids = sorted(row["id"] for row in holdout)
        CLAIMS.mkdir(exist_ok=True)
        for claim in CLAIMS.glob(f'{spec["model"]}-*.json'):
            if set(ids).intersection(read(claim)["ids"]):
                raise ValueError(f"Holdout games were already read; see {claim}")
        games = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        write_once(CLAIMS / f'{spec["model"]}-{games[:32]}.json',
                   {"spec_sha256": args.spec_sha256, "ids": ids})
        with Path(spec["holdout_out"]).open("x", encoding="utf-8") as handle:
            summary = metrics(holdout, train + val + holdout, spec)
            if spec["model"] == "winner":
                summary["newest_86_in_holdout"] = metrics(holdout[-86:], [], spec)
            json.dump(summary, handle, indent=2, allow_nan=False)
        return
    if spec["model"] == "total" and not args.history:
        raise ValueError("Totals forecasts require --history")
    rows = slate(read(args.slate))
    history = slate(read(args.history)) if args.history else []
    now = datetime.now(UTC)
    if not rows or any(
        day(timestamp(row["tip"])).isoformat() != args.date or "final" in row for row in rows
    ):
        raise ValueError("Pregame slate must contain only games on the requested ET date")
    root = Path(args.runtime_root).resolve()
    out = root / "research" / "nba_dec26_accuracy"
    if not (root / "research").is_dir() or out.resolve() != out:
        raise ValueError("Runtime research directory is missing or resolves outside the runtime root")
    out.mkdir(exist_ok=True)
    # Use only packets that already exist at issue time. Games after cutoff cannot be backfilled.
    history = [row for row in history if (row.get("final") or {}).get("observed")
               and timestamp(row["final"]["observed"]) <= now]
    window = timedelta(minutes=spec.get("issue_minutes", 15))
    for row in rows:
        decision = cutoff(row)
        if now < decision - window:
            continue
        # One file per event: the first record stands, so no forecast can be picked after the fact.
        event = hashlib.sha256(row["id"].encode()).hexdigest()[:16]
        path = out / f'{args.date}-{spec["model"]}-{event}.json'
        if any(out.glob(f'*-{spec["model"]}-{event}.json')):
            continue
        record = {"issued_at": now.isoformat(), "spec_sha256": args.spec_sha256}
        if now > decision:
            write_once(path, record | {"row": {
                "id": row["id"], "tip": row["tip"], "cutoff": decision.isoformat(),
                "status": "NO_CALL", "reason": "missed_cutoff"}})
            continue
        filtered = row.copy()
        for key in ("spread", "total_line"):
            filtered[key] = [quote for quote in row.get(key, []) if timely(quote, now)]
        if not timely(row.get(spec["model"]), now):
            filtered.pop(spec["model"], None)
        write_once(path, record | {"row": predict(filtered, history, spec)})


if __name__ == "__main__":
    main()
