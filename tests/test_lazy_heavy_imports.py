"""Process start-up speed: the scheduled entry points must not import the heavy numeric stack.

About 25 Python processes start per daily run plus the buyer workers every few minutes, and a plain
``import model_prediction.cli`` used to load sklearn, pandas, scipy, polars, duckdb, openpyxl and pypdf
(8.6 to 15.7 s measured on 2026-12-06). Those packages are now imported by the function that needs them
(or, for polars in the NFL modules, through ``lazy_module.LazyModule``). This file pins that, and that
every lazily imported name still resolves when it is used. A failure here means a new top-level import
brought the cost back; move it into the function that needs it.
"""

from __future__ import annotations

import ast
import copy
import importlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import model_prediction

SRC = Path(model_prediction.__file__).resolve().parent

# Packages whose import costs 0.1 s or more and that no scheduled entry point needs at start-up.
HEAVY = (
    "sklearn",
    "scipy",
    "pandas",
    "polars",
    "duckdb",
    "pypdf",
    "joblib",
    "xgboost",
    "pybaseball",
    "pydantic",
)

# openpyxl is also heavy, but the buyer workers still load it through the dashboard package
# (portfolio/ncaab_paper_trial.py imports dashboard.picks, and each dashboard module guards
# `from openpyxl import load_workbook` with a module-level `load_workbook is None` check that tests
# inspect), so only the entry points without that chain are held to it.
_HEAVY_NO_SCIPY = tuple(name for name in HEAVY if name != "scipy")
ENTRY_POINTS: dict[str, tuple[str, ...]] = {
    # scipy stays: models/ncaab_spread_v6.py (byte-hash pinned by the NCAAB candidate study, so not editable)
    # imports scipy.stats at module level and college_basketball_forward imports that module.
    "model_prediction.cli": (*_HEAVY_NO_SCIPY, "openpyxl"),
    "model_prediction.cli_production": (*HEAVY, "openpyxl"),
    "model_prediction.run_supervisor": (*HEAVY, "openpyxl"),
    "model_prediction.nba_pretip_capture_worker": (*HEAVY, "openpyxl"),
    "model_prediction.auto_buyer_live_worker": (*HEAVY, "openpyxl"),
    "model_prediction.auto_buyer_cancel_worker": (*HEAVY, "openpyxl"),
    "model_prediction.auto_buyer_worker": HEAVY,
    "model_prediction.auto_buyer_chores_worker": HEAVY,
}

# Files whose heavy imports were moved into functions (or behind a LazyModule).
LAZY_FILES = (
    "backtester.py",
    "data_sources/nba_injury_report.py",
    "data_sources/nfl_efficiency_snapshot.py",
    "data_sources/wnba_injuries.py",
    "features/nfl_efficiency.py",
    "features/nfl_pregame_line.py",
    "model_ledger.py",
    "research_incumbent_evaluation.py",
    "total_score.py",
    "validation.py",
    "wnba_availability_evaluation.py",
    "xlsx_ledger.py",
)
_HEAVY_ROOTS = (*HEAVY, "openpyxl")


def _run(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter that imports this checkout's package."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC.parent), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300, check=False
    )


def _heavy_loaded(statement: str, names: tuple[str, ...]) -> list[str]:
    code = (
        "import json, sys\n"
        f"{statement}\n"
        f"print(json.dumps([n for n in {list(names)!r} if n in sys.modules]))\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", sorted(ENTRY_POINTS))
def test_entry_point_import_does_not_load_the_heavy_stack(module: str) -> None:
    assert _heavy_loaded(f"import {module}", ENTRY_POINTS[module]) == []


def test_cli_help_path_does_not_load_the_heavy_stack() -> None:
    """`cli forecast --help` builds the parser and exits; nothing on that path needs the numeric stack."""
    statement = (
        "from model_prediction.cli import main\n"
        "try:\n"
        "    main(['forecast', '--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
    )
    assert _heavy_loaded(statement, (*_HEAVY_NO_SCIPY, "openpyxl")) == []


def _function_level_heavy_imports(path: Path) -> tuple[list[tuple[str, str | None]], list[str]]:
    """(package, name) pairs imported inside functions, plus heavy imports left at module level.

    Module-level imports under ``if TYPE_CHECKING:`` are annotations only and do not count.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nested: list[tuple[str, str | None]] = []
    top_level: list[str] = []

    def heavy(node: ast.AST) -> list[tuple[str, str | None]]:
        if isinstance(node, ast.Import):
            return [(a.name, None) for a in node.names if a.name.split(".")[0] in _HEAVY_ROOTS]
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and (node.module or "").split(".")[0] in _HEAVY_ROOTS
        ):
            return [(node.module or "", a.name) for a in node.names]
        return []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for inner in ast.walk(node):
                nested.extend(heavy(inner))
    for node in tree.body:
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            if test == "TYPE_CHECKING":
                continue
        top_level.extend(f"{pkg}.{name}" if name else pkg for pkg, name in heavy(node))
    return nested, top_level


@pytest.mark.parametrize("relative", LAZY_FILES)
def test_touched_modules_keep_heavy_imports_out_of_module_level(relative: str) -> None:
    _, top_level = _function_level_heavy_imports(SRC / relative)
    assert top_level == [], f"{relative} imports {top_level} at module level"


def test_every_function_level_heavy_import_resolves() -> None:
    """A typo or a renamed package attribute in a deferred import would only fail when the function runs."""
    checked = 0
    for relative in LAZY_FILES:
        nested, _ = _function_level_heavy_imports(SRC / relative)
        for package, name in nested:
            module = importlib.import_module(package)
            if name is not None:
                assert hasattr(module, name) or _submodule_exists(package, name), (
                    f"{relative}: {package}.{name}"
                )
            checked += 1
    assert (
        checked >= 15
    )  # the deferred imports this patch added; a refactor that drops them must update LAZY_FILES


def _submodule_exists(package: str, name: str) -> bool:
    try:
        importlib.import_module(f"{package}.{name}")
    except ImportError:
        return False
    return True


# ------------------------------------------------------------------ LazyModule


def test_lazy_module_imports_on_first_attribute_access_and_returns_the_real_module_members() -> None:
    result = _run(
        "import sys\n"
        "from model_prediction.lazy_module import LazyModule\n"
        "lazy = LazyModule('graphlib')\n"
        "assert 'graphlib' not in sys.modules, 'constructing a LazyModule must not import'\n"
        "assert 'not loaded' in repr(lazy)\n"
        "sorter = lazy.TopologicalSorter\n"
        "import graphlib\n"
        "assert sorter is graphlib.TopologicalSorter\n"
        "assert 'graphlib' in sys.modules and 'loaded' in repr(lazy)\n"
        "assert lazy.CycleError is graphlib.CycleError\n"
        "print('ok')\n"
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "ok"


def test_lazy_module_surfaces_import_and_attribute_errors_on_use() -> None:
    from model_prediction.lazy_module import LazyModule

    missing = LazyModule("model_prediction_no_such_package")
    with pytest.raises(ModuleNotFoundError):
        missing.anything  # noqa: B018 -- the access is the test
    with pytest.raises(AttributeError):
        LazyModule("math").no_such_member  # noqa: B018


# ------------------------------------------------------------------ deferred call sites still work


def test_backtester_market_probability_uses_scipy_lazily() -> None:
    from scipy.stats import poisson, skellam

    from model_prediction.backtester import _market_probability
    from model_prediction.domain import MarketType

    win, push = _market_probability(4.0, 3.0, MarketType.TOTAL, "over", 6.5)
    assert win == pytest.approx(float(poisson.sf(6, 7.0)))
    assert push == 0.0
    win, push = _market_probability(4.0, 3.0, MarketType.SPREAD, "home", -1.0)
    assert win == pytest.approx(float(skellam.sf(1, 4.0, 3.0)))
    assert push == pytest.approx(float(skellam.pmf(1, 4.0, 3.0)))
    home, extra = _market_probability(4.0, 3.0, MarketType.MONEYLINE, "home", None)
    assert 0.5 < home < 1.0 and extra == 0.0


def test_wnba_probit_adjustment_uses_scipy_lazily() -> None:
    from model_prediction.wnba_availability_evaluation import adjust_home_probability

    assert adjust_home_probability(0.5, 0.0, 12.0) == pytest.approx(0.5)
    assert adjust_home_probability(0.5, 6.0, 12.0) > 0.5


def test_closing_home_favouritism_reads_a_verified_parquet_schedule(tmp_path: Path) -> None:
    import hashlib

    import polars as pl

    from model_prediction.features.nfl_pregame_line import closing_home_favouritism

    assert closing_home_favouritism(tmp_path) == {}
    folder = tmp_path / "processed" / "nfl" / "efficiency_snapshots" / "20261201T000000Z"
    folder.mkdir(parents=True)
    schedule = folder / "schedule.parquet"
    pl.DataFrame({"espn": ["401", "402", None], "spread_line": [3.5, None, 7.0]}).write_parquet(schedule)
    digest = hashlib.sha256(schedule.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(
        json.dumps({"sha256": {"schedule.parquet": digest}}), encoding="utf-8"
    )
    assert closing_home_favouritism(tmp_path) == {"401": 3.5}
    (folder / "manifest.json").write_text(
        json.dumps({"sha256": {"schedule.parquet": "0" * 64}}), encoding="utf-8"
    )
    assert closing_home_favouritism(tmp_path) == {}


def test_nfl_modules_bind_polars_lazily_and_it_is_the_real_module() -> None:
    import polars

    from model_prediction.data_sources import nfl_efficiency_snapshot
    from model_prediction.features import nfl_efficiency

    for module in (nfl_efficiency, nfl_efficiency_snapshot):
        assert module.pl.DataFrame is polars.DataFrame
        assert module.pl.exceptions.PolarsError is polars.exceptions.PolarsError


def test_xlsx_ledger_number_format_and_round_trip_with_deferred_openpyxl(tmp_path: Path) -> None:
    # The summary sheet's formulas need the real column names (status, result, record_type, ...).
    from model_prediction.ledger import FIELDNAMES
    from model_prediction.xlsx_ledger import _number_format, read_xlsx_rows, write_xlsx_rows_atomic

    assert _number_format("settled_at_utc") == "@"
    path = tmp_path / "ledger.xlsx"
    row = dict.fromkeys(FIELDNAMES, "")
    row.update({"pick_id": "p1", "status": "open", "record_type": "QUALIFIED_SHADOW_CALL"})
    write_xlsx_rows_atomic(path, FIELDNAMES, [row])
    headers, rows = read_xlsx_rows(path)
    assert headers == FIELDNAMES
    assert rows[0]["pick_id"] == "p1"


def test_research_incumbent_evaluation_defers_the_research_stack_but_still_reaches_it() -> None:
    from model_prediction.learned_replay import replay_snapshot
    from model_prediction.research_incumbent_evaluation import predictive_metrics

    assert callable(replay_snapshot)
    pairs = [
        {
            "home_won": index % 2,
            "date": f"2026-01-{1 + index % 9:02d}",
            "incumbent_home_probability": 0.5,
            "candidate_home_probability": 0.6 if index % 2 else 0.4,
        }
        for index in range(40)
    ]
    result = predictive_metrics(pairs)
    assert result is not None
    assert result["events"] == 40
    assert result["candidate"]["brier"] < result["incumbent"]["brier"]
    assert set(result["brier_gain_date_bootstrap"]) == {"mean", "lower_95", "upper_95"}


def test_three_way_variant_fits_with_deferred_sklearn() -> None:
    from model_prediction.validation import ValidationRow, evaluate_variant_3way

    def rows(start: int, count: int) -> list[ValidationRow]:
        return [
            ValidationRow(
                date=f"2026-01-{1 + index % 28:02d}",
                event_id=str(index),
                outcome=index % 2,
                elo_probability=0.3 + 0.4 * ((index % 3) / 2),
                trend_gap=float((index % 5) - 2),
                park_factor=1.0,
                weather_factor=1.0,
                park_available=False,
                weather_available=False,
                outcome_3way=index % 3,
            )
            for index in range(start, start + count)
        ]

    result = evaluate_variant_3way(rows(0, 90), rows(90, 30), rows(120, 30), ("elo_probability", "trend_gap"))
    assert result["features"] == ["elo_probability", "trend_gap"]
    assert set(result["coefficients_by_class"]) == {"class_0", "class_1", "class_2"}


def test_total_score_validation_fits_ridge_with_deferred_sklearn(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from model_prediction.features.base import GameRecord
    from model_prediction.total_score import validate_total_score_model

    teams = ("A", "B", "C", "D")
    start = datetime(2024, 1, 1, tzinfo=UTC)
    games = []
    for index in range(400):
        away = teams[index % 4]
        home = teams[(index + 1 + index // 4) % 4]
        if home == away:
            home = teams[(teams.index(home) + 1) % 4]
        games.append(
            GameRecord(
                event_id=str(index),
                event_start_utc=(start + timedelta(days=index)).isoformat(),
                league="TEST",
                away_team=away,
                home_team=home,
                away_score=80 + teams.index(away) * 5 + index % 7,
                home_score=82 + teams.index(home) * 4 + (index * 3) % 9,
            )
        )
    store = SimpleNamespace(load_games=lambda _sport: games, data_root=tmp_path)
    result = validate_total_score_model(store, "test")  # type: ignore[arg-type]
    assert result["status"] in {"validated", "no_improvement"}
    assert result["model"]["method"] == "ridge_regression"
    assert len(result["model"]["coefficients"]) == len(result["model"]["feature_names"])


# ------------------------------------------------------------------ LazyModule: copy, pickle, patching


def test_lazy_module_dunder_and_slot_lookups_raise_without_importing() -> None:
    from model_prediction.lazy_module import LazyModule

    lazy = LazyModule("model_prediction_no_such_package")  # importing it would raise ModuleNotFoundError
    for name in ("__deepcopy__", "__wrapped__", "__len__"):
        assert getattr(lazy, name, None) is None
    # a half-built instance (what copy/pickle machinery allocates before filling it) must not recurse
    blank = LazyModule.__new__(LazyModule)
    with pytest.raises(AttributeError):
        blank._module  # noqa: B018
    with pytest.raises(AttributeError):
        blank._name  # noqa: B018
    assert "not loaded" in repr(lazy)


def test_lazy_module_copy_deepcopy_and_pickle_give_a_fresh_proxy() -> None:
    from model_prediction.lazy_module import LazyModule

    lazy = LazyModule("math")
    assert lazy.pi  # loads the real module; the copies must still work and must not try to copy the module
    for clone in (
        copy.copy(lazy),
        copy.deepcopy(lazy),
        pickle.loads(pickle.dumps(lazy)),
    ):
        assert isinstance(clone, LazyModule)
        assert "not loaded" in repr(clone)
        assert clone.sqrt(9) == 3.0
    unloaded = LazyModule("math")
    assert pickle.loads(pickle.dumps(unloaded)).pi == lazy.pi


def test_lazy_module_attribute_writes_reach_the_real_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import math

    from model_prediction.lazy_module import LazyModule

    lazy = LazyModule("math")
    original = math.pi
    monkeypatch.setattr(lazy, "pi", 3.0)
    assert math.pi == 3.0 and lazy.pi == 3.0
    monkeypatch.undo()
    assert math.pi == original
    lazy.model_prediction_test_marker = 7  # type: ignore[attr-defined]
    assert math.model_prediction_test_marker == 7  # type: ignore[attr-defined]
    del lazy.model_prediction_test_marker
    assert not hasattr(math, "model_prediction_test_marker")


# ------------------------------------------------------------------ daily warm-up on the main thread


def _cli_main_module() -> ModuleType:
    import model_prediction.cli  # noqa: F401  (ensures the submodule is loaded)

    return sys.modules["model_prediction.cli.main"]


def test_pool_warmup_imports_the_whole_list_in_a_fresh_interpreter() -> None:
    result = _run(
        "import json, sys\n"
        "import model_prediction.cli\n"
        "m = sys.modules['model_prediction.cli.main']\n"
        "assert 'sklearn.linear_model' not in sys.modules and 'polars' not in sys.modules\n"
        "m._warm_pool_imports()\n"
        "print(json.dumps([n for n in m._POOL_WARMUP_MODULES if n not in sys.modules]))\n"
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def _stub_main_environment(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    module = _cli_main_module()
    monkeypatch.setattr(module, "load_config", lambda: {"project": {}, "research_scoring": {}})
    monkeypatch.setattr(module, "audit_path", lambda config: "audit")
    monkeypatch.setattr(module, "config_path", lambda: "config")
    monkeypatch.setattr(module, "entity_registry_path", lambda config: "entities")
    monkeypatch.setattr(module, "ledger_path", lambda config: "ledger/picks.xlsx")
    monkeypatch.setattr(module, "AuditLog", lambda path: object())
    monkeypatch.setattr(module.EntityRegistry, "from_json", staticmethod(lambda path: object()))
    monkeypatch.setattr(module, "TeamBanList", lambda *args: object())
    monkeypatch.setattr(module, "MultiSportPickLedger", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "_warm_pool_imports", lambda: calls.append("warm"))
    monkeypatch.setattr(module, "run_daily", lambda *args: calls.append("run_daily") or {})


def test_daily_command_warms_the_pool_imports_before_the_pools_start(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _stub_main_environment(monkeypatch, calls)
    _cli_main_module().main(["daily", "--date", "2026-12-06", "--skip-settlement"])
    assert calls == ["warm", "run_daily"]


def test_help_and_other_commands_do_not_warm_the_pool_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _stub_main_environment(monkeypatch, calls)
    main = _cli_main_module().main
    for argv in (["--help"], ["daily", "--help"], ["forecast", "--help"]):
        with pytest.raises(SystemExit):
            main(argv)
    assert calls == []
