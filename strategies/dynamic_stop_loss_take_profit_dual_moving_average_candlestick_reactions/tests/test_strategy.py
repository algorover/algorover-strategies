from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions import __all__
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions.strategy import DynamicStopDualMovingAverageCandlestickStrategy
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions.strategy import DynamicStopDualMovingAverageCandlestickStrategyConfig
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions.strategy import build_signal
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions.strategy import detect_engulfing
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions.strategy import protection_touched
from strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
StrategyCls = DynamicStopDualMovingAverageCandlestickStrategy
CONFIG_CLS = DynamicStopDualMovingAverageCandlestickStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-stop-loss-take-profit-dual-moving-average-candlestick-reactions"
# Legacy fixed quantity 1.0 ETH at the benchmark-window median close 1860.175 / 10000.
LEGACY_NOTIONAL = 1.0 * 1860.175 / 10000.0
STOP_PARAMS = ("stop_loss_percent",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
]


class SignalTest(unittest.TestCase):
    def test_detects_exact_source_engulfing_boundaries(self) -> None:
        self.assertEqual(detect_engulfing(10.0, 8.0, 8.0, 10.0), "LONG")
        self.assertEqual(detect_engulfing(8.0, 10.0, 10.0, 8.0), "SHORT")
        self.assertIsNone(detect_engulfing(10.0, 8.0, 8.1, 10.0))
        self.assertIsNone(detect_engulfing(8.0, 10.0, 9.9, 8.0))

    def test_source_defaults_build_long_and_short_protection(self) -> None:
        long_signal = build_signal("LONG", 100.0, 2.0, 4.0)
        short_signal = build_signal("SHORT", 100.0, 2.0, 4.0)
        self.assertAlmostEqual(long_signal.stop_price, 98.0)
        self.assertAlmostEqual(long_signal.take_profit_price, 104.0)
        self.assertAlmostEqual(short_signal.stop_price, 102.0)
        self.assertAlmostEqual(short_signal.take_profit_price, 96.0)
        self.assertTrue(protection_touched(long_signal, high=103.0, low=98.0))
        self.assertTrue(protection_touched(short_signal, high=101.0, low=96.0))

    def test_explicit_config_preserves_fmz_input_defaults(self) -> None:
        config = DynamicStopDualMovingAverageCandlestickStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(float(config.stop_loss_percent), 2.0)
        self.assertEqual(float(config.take_profit_percent), 4.0)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = defaults["strategy"]
        market = defaults["backtest"]["markets"][0]
        config = DynamicStopDualMovingAverageCandlestickStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            stop_loss_percent=strategy["stop_loss_percent"],
            take_profit_percent=strategy["take_profit_percent"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(defaults["backtest"]["days"], 0)

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "dynamic_stop_loss_take_profit_dual_moving_average_candlestick_reactions",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DynamicStopDualMovingAverageCandlestickStrategy)
        self.assertIs(resolved.config_cls, DynamicStopDualMovingAverageCandlestickStrategyConfig)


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
        result = getattr(StrategyCls, SIZE_METHOD)(stub, 100.0)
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
            StrategyCls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = StrategyCls(_config())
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




def _bar(high, low, close=100.0):
    return SimpleNamespace(open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, side=None, pending=False, signal=None, active=None):
    calls = []
    state = {"side": side, "pending": pending, "positions": [object()] if side else []}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _active_signal=active,
        _signal_for_bar=lambda open_price, close: signal,
        _position_side=lambda: state["side"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(StrategyCls, name), stub))
    return stub, calls, state


LONG = build_signal("LONG", 100.0, 2.0, 4.0)
SHORT = build_signal("SHORT", 100.0, 2.0, 4.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(side="SHORT", signal=LONG, active=SHORT)
    StrategyCls._process_bar(stub, _bar(101.0, 99.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("LONG", 100.0)
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = ("LONG", 100.0)
    state.update(side=None, positions=[], pending=True)
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = ("LONG", 100.0)
    state["pending"] = False
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "LONG", 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(side="LONG", signal=LONG, active=LONG)
    StrategyCls._process_bar(stub, _bar(101.0, 99.0), allow_orders=True)
    assert calls == []


def test_stop_touch_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(side="LONG", signal=SHORT, active=LONG)
    StrategyCls._process_bar(stub, _bar(101.0, 98.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._active_signal is None


def test_position_without_levels_is_closed():
    stub, calls, _ = _stub(side="SHORT")
    StrategyCls._process_bar(stub, _bar(101.0, 99.0), allow_orders=True)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=LONG)
    stub._exit_pending = True
    StrategyCls._process_bar(stub, _bar(101.0, 99.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    StrategyCls._process_bar(stub, _bar(101.0, 99.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 100.0)
