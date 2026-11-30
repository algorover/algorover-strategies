from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.halftrend_hema_sma_false_signals import __all__
from strategies.halftrend_hema_sma_false_signals.strategy import HalftrendHemaSmaFalseSignals
from strategies.halftrend_hema_sma_false_signals.strategy import HalftrendHemaSmaFalseSignalsConfig
from strategies.halftrend_hema_sma_false_signals.strategy import HalftrendHemaSmaSignal
from strategies.halftrend_hema_sma_false_signals.strategy import _Halftrend
from strategies.halftrend_hema_sma_false_signals.strategy import _HullEstimate
from strategies.halftrend_hema_sma_false_signals.strategy import _WeightedMovingAverage


class MovingAverageTest(unittest.TestCase):
    def test_wma_uses_the_newest_value_as_the_heaviest(self) -> None:
        average = _WeightedMovingAverage(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertAlmostEqual(average.update(3.0), 14.0 / 6.0)

    def test_default_hema_becomes_ready_after_twenty_five_bars(self) -> None:
        estimate = _HullEstimate(50)
        for _ in range(24):
            self.assertIsNone(estimate.update(10.0))
        self.assertAlmostEqual(estimate.update(10.0), 10.0)


class HalftrendTest(unittest.TestCase):
    def test_emits_sell_and_buy_only_when_the_recursive_trend_changes(self) -> None:
        halftrend = _Halftrend(1)
        self.assertIsNone(halftrend.update(10.0, 9.0, 9.5))
        self.assertIsNone(halftrend.update(11.0, 10.1, 10.5))
        self.assertEqual(halftrend.update(9.0, 8.0, 8.5), "SELL")
        self.assertEqual(halftrend.update(10.0, 9.5, 9.8), "BUY")


class CombinedSignalTest(unittest.TestCase):
    def test_long_requires_buy_transition_and_body_above_both_averages(self) -> None:
        signal = HalftrendHemaSmaSignal(150, 50, 1, False)
        signal._halftrend.update = lambda high, low, close: "BUY"  # type: ignore[method-assign]
        signal._sma.update = lambda value: 90.0  # type: ignore[method-assign]
        signal._hema.update = lambda value: 100.0  # type: ignore[method-assign]
        self.assertEqual(signal.update(101.0, 103.0, 99.0, 102.0, 102.0), "LONG")

    def test_full_candle_filter_rejects_a_wick_crossing_hema(self) -> None:
        signal = HalftrendHemaSmaSignal(150, 50, 1, True)
        signal._halftrend.update = lambda high, low, close: "BUY"  # type: ignore[method-assign]
        signal._sma.update = lambda value: 90.0  # type: ignore[method-assign]
        signal._hema.update = lambda value: 100.0  # type: ignore[method-assign]
        self.assertIsNone(signal.update(101.0, 103.0, 99.0, 102.0, 102.0))

    def test_short_preserves_the_inverse_source_filters(self) -> None:
        signal = HalftrendHemaSmaSignal(150, 50, 1, False)
        signal._halftrend.update = lambda high, low, close: "SELL"  # type: ignore[method-assign]
        signal._sma.update = lambda value: 110.0  # type: ignore[method-assign]
        signal._hema.update = lambda value: 100.0  # type: ignore[method-assign]
        self.assertEqual(signal.update(99.0, 101.0, 97.0, 98.0, 98.0), "SHORT")


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["HalftrendHemaSmaFalseSignals", "HalftrendHemaSmaFalseSignalsConfig"],
        )
        exported = [HalftrendHemaSmaFalseSignals, HalftrendHemaSmaFalseSignalsConfig]
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "INSTR-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close),
                           open=_price(close if open_ is None else open_))


def _orders(calls):
    return [c for c in calls if c[0] not in ("advance",)]


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.halftrend_hema_sma_false_signals import strategy as strategy_module

STRATEGY_CLS = HalftrendHemaSmaFalseSignals
CONFIG_CLS = HalftrendHemaSmaFalseSignalsConfig
SIZING = "_qty"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
LEGACY_NOTIONAL = 0.0186
STOP_PARAMS = ("stop_loss_pct",)
NONE_HOOKS = {"_update_signal": lambda bar: None}
LONG_HOOKS = {"_update_signal": lambda bar: "LONG"}
SHORT_HOOKS = {"_update_signal": lambda bar: "SHORT"}


BIND = ("_stop_hit", "_latch_exit", "_is_flat", "_flip")


def _bar_stub(*, long=False, short=False, pending=False, hooks=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT,
                                  "bar_type": BAR, "stop_loss_pct": 10.0}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for key, value in {**NONE_HOOKS, **(hooks or {})}.items():
        setattr(stub, key, value)
    for name in BIND:
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, hooks=LONG_HOOKS)
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert _orders(calls) and set(_orders(calls)) == {("close", INSTRUMENT, True)}
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_flip_not_opened_while_opposite_side_open_or_pending():
    stub, calls, state = _bar_stub(long=True, hooks=SHORT_HOOKS)
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, hooks=SHORT_HOOKS)
    STRATEGY_CLS.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    state2["pending"] = True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(hooks=SHORT_HOOKS)
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 99.0)]


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, hooks=SHORT_HOOKS, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_stop_boundaries_use_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert _orders(calls) == []
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_uses_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(219.0, 199.0, 210.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(220.0, 199.0, 210.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, hooks=LONG_HOOKS)
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and ("enter", OrderSide.BUY, 100.0) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, hooks=LONG_HOOKS)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == []


def test_fixed_quantity_mapping_uses_real_median_price():
    cfg = _preset()["strategy"]
    # Legacy fixed 1 ETH at the 2026-05-22..2026-08-19 median daily close 1860.175 USDT.
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1860.0)
