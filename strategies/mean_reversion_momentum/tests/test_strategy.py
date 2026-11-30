from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.mean_reversion_momentum as package
from strategies.mean_reversion_momentum.strategy import MeanReversionMomentum
from strategies.mean_reversion_momentum.strategy import MeanReversionMomentumConfig
from strategies.mean_reversion_momentum.strategy import evaluate_signals
from strategies.mean_reversion_momentum.strategy import linear_regression
from strategies.mean_reversion_momentum.strategy import population_standard_deviation
from strategies.mean_reversion_momentum.strategy import protective_exit_triggered


class MeanReversionMomentumTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = MeanReversionMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.trade_mode, "Both")
        self.assertEqual(config.lookback, 10)
        self.assertEqual(config.upper_threshold, 1.0)
        self.assertEqual(config.lower_threshold, -1.0)
        self.assertEqual(config.source, "close")
        self.assertEqual(config.exit_mode, "MA")
        self.assertEqual(config.exit_length, 10)
        self.assertEqual(config.trend_length, 200)
        self.assertEqual(config.trend_filter, "Above")
        self.assertTrue(config.profit_target_enabled)
        self.assertEqual(config.profit_target_pct, 1.0)
        self.assertTrue(config.stop_loss_enabled)
        self.assertEqual(config.stop_loss_pct, 1.0)

    def test_regression_and_deviation_match_source_formulas(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(linear_regression(values, 4), 4.0)
        self.assertAlmostEqual(
            population_standard_deviation(values, 4),
            1.118033988749895,
        )

    def test_signal_direction_and_trend_filter_match_source(self):
        closes = [100.0] * 9 + [70.0]
        long_signal = evaluate_signals(
            closes,
            closes,
            lookback=10,
            upper_threshold=1.0,
            lower_threshold=-1.0,
            exit_mode="MA",
            exit_length=10,
            trend_length=3,
            trend_filter="Below",
            trade_mode="Both",
        )
        self.assertIsNotNone(long_signal)
        assert long_signal is not None
        self.assertTrue(long_signal.enter_long)
        self.assertFalse(long_signal.enter_short)

        rising = [100.0] * 9 + [130.0]
        short_signal = evaluate_signals(
            rising,
            rising,
            lookback=10,
            upper_threshold=1.0,
            lower_threshold=-1.0,
            exit_mode="LR",
            exit_length=3,
            trend_length=3,
            trend_filter="Above",
            trade_mode="Both",
        )
        self.assertIsNotNone(short_signal)
        assert short_signal is not None
        self.assertTrue(short_signal.enter_short)
        self.assertFalse(short_signal.enter_long)

    def test_profit_and_stop_distances_preserve_signed_stop_default(self):
        self.assertTrue(
            protective_exit_triggered(
                is_long=True,
                entry_price=100.0,
                current_close=100.0,
                bar_high=101.0,
                bar_low=99.5,
                profit_target_enabled=True,
                profit_target_pct=1.0,
                stop_loss_enabled=True,
                stop_loss_pct=-1.0,
            ),
        )
        self.assertTrue(
            protective_exit_triggered(
                is_long=False,
                entry_price=100.0,
                current_close=100.0,
                bar_high=101.0,
                bar_low=99.5,
                profit_target_enabled=False,
                profit_target_pct=1.0,
                stop_loss_enabled=True,
                stop_loss_pct=-1.0,
            ),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = MeanReversionMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_length)
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [MeanReversionMomentumConfig])
        self.assertEqual(strategies, [MeanReversionMomentum])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.mean_reversion_momentum import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MeanReversionMomentum
CONFIG_CLS = strategy_module.MeanReversionMomentumConfig
SIZE_METHOD = "_qty"
SLUG = "mean-reversion-momentum"
LEGACY_NOTIONAL = 0.0061133
INVALID = [{"order_fraction": 0.01}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"stop_loss_enabled": False}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_latch_exit", "_is_flat"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _signals(*, enter_long=False, enter_short=False, exit_long=False, exit_short=False):
    return strategy_module.SignalState(z_score=0.0, exit_level=100.0, trend_level=90.0,
                                       enter_long=enter_long, enter_short=enter_short,
                                       exit_long=exit_long, exit_short=exit_short)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, is_long=long, is_short=short)] if (long or short) else []
    state = {"positions": positions, "pending": pending}
    cfg = {**_preset()["strategy"]}
    cfg.update(instrument_id="TEST-PERP.BINANCE", bar_type=BAR)
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=SimpleNamespace(**cfg),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _append_values=lambda bar: None, _source_values=[], _close_values=[],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, bar, signals):
    with patch.object(strategy_module, "evaluate_signals", return_value=signals):
        Strategy.on_bar(stub, bar)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_managed_size_and_pending_blocks():
    stub, calls, _ = _bar_stub()
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_long=True))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(pending=True)
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_short=True))
    assert not calls


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True)
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_short=True))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.SELL, 100.0)
    _closed(stub)  # still long: nothing opens
    assert not _entries(calls)
    stub, calls, state = _bar_stub(short=True)
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_long=True))
    state["positions"] = []
    state["pending"] = True
    _closed(stub)
    assert not _entries(calls)
    stub, calls, state = _bar_stub(short=True)
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_long=True))
    state["positions"] = []
    _closed(stub)
    assert _entries(calls) == [("enter", OrderSide.BUY, 100.0)] and stub._deferred_entry is None


def test_stop_from_actual_average_entry_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, _market_bar(100.5, 99.01, 100.0), _signals(enter_short=True))
    assert ("cancel",) not in calls
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, _market_bar(100.5, 99.0, 100.0), _signals(enter_short=True))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert stub._deferred_entry is None
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, _market_bar(101.0, 99.5, 100.0), _signals())
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_stop_rebuilt_from_cache_average_entry():
    # No strategy-local stop state exists: the level always derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _run(stub, _market_bar(200.5, 198.02, 199.0), _signals())
    assert not calls
    _run(stub, _market_bar(200.5, 197.0, 199.0), _signals())
    assert calls[:2] == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_long=True))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(enter_long=True))
    assert stub._exit_pending is False and _entries(calls) == [("enter", OrderSide.BUY, 100.0)]


def test_mean_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(100.5, 99.5, 100.0), _signals(exit_long=True))
    assert calls == [("close", True)]
