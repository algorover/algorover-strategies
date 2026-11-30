from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_reversal.strategy import crossover_signal
from strategies.dual_moving_average_crossover_reversal.strategy import (
    DualMovingAverageCrossoverReversalConfig,
)
from strategies.dual_moving_average_crossover_reversal.strategy import holding_period_expired
from strategies.dual_moving_average_crossover_reversal.strategy import RollingSimpleMovingAverage
from strategies.dual_moving_average_crossover_reversal.strategy import SignalDirection


class DualMovingAverageCrossoverReversalTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualMovingAverageCrossoverReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=9,
            medium_period=14,
            slow_period=50,
            holding_bars=5,
            warmup_days=50,
            initial_capital=100000.0,
            order_fraction=0.00186,
        )

        self.assertEqual(config.fast_period, 9)
        self.assertEqual(config.medium_period, 14)
        self.assertEqual(config.slow_period, 50)
        self.assertEqual(config.holding_bars, 5)

    def test_simple_moving_average_uses_fixed_window(self) -> None:
        average = RollingSimpleMovingAverage(3)
        for close in (1.0, 2.0, 3.0):
            average.update(close)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)

        average.update(6.0)
        self.assertEqual(average.value, 11.0 / 3.0)

    def test_crossover_direction_and_slow_filter(self) -> None:
        self.assertIs(crossover_signal(9.0, 9.0, 10.0, 9.5, 8.0, 11.0), SignalDirection.LONG)
        self.assertIs(crossover_signal(10.0, 9.0, 8.0, 9.0, 10.0, 7.0), SignalDirection.SHORT)
        self.assertIsNone(crossover_signal(9.0, 10.0, 11.0, 10.0, 12.0, 11.0))
        self.assertIsNone(crossover_signal(10.0, 9.0, 8.0, 9.0, 7.0, 8.0))

    def test_holding_period_expires_after_five_bars(self) -> None:
        self.assertFalse(holding_period_expired(None))
        self.assertFalse(holding_period_expired(4))
        self.assertTrue(holding_period_expired(5))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        values = dict(strategy)
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualMovingAverageCrossoverReversalConfig(**values)

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.medium_period)
        self.assertLess(config.medium_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_moving_average_crossover_reversal import strategy as strategy_module
from strategies.dual_moving_average_crossover_reversal.strategy import (
    DualMovingAverageCrossoverReversal,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy = DualMovingAverageCrossoverReversal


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
        result = Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 5.0 * 0.00186 / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-crossover-reversal"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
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


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None, bars_since_entry=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               holding_bars=5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        previous_fast=1.0, previous_medium=1.0, bars_since_entry=bars_since_entry,
        fast_sma=SimpleNamespace(value=1.0), medium_sma=SimpleNamespace(value=1.0),
        slow_sma=SimpleNamespace(value=1.0),
        _exit_pending=False, _deferred_entry=None,
        _update_averages=lambda close: None,
        _averages_initialized=lambda: True,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda direction, price: calls.append(("enter", direction, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_enter_or_reverse", "_close_position"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _on_bar(stub, bar, signal):
    with patch.object(strategy_module, "crossover_signal", return_value=signal):
        Strategy.on_bar(stub, bar)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    _on_bar(stub, _bar(102.0, 98.0, 101.0), SignalDirection.LONG)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (SignalDirection.LONG, 101.0)
    assert stub.bars_since_entry == 0
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", SignalDirection.LONG, 101.0)
    assert stub._deferred_entry is None


def test_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _bar(102.0, 98.0, 99.0), SignalDirection.SHORT)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True)
    _on_bar(stub2, _bar(102.0, 98.0, 99.0), SignalDirection.SHORT)
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_aligned_signal_does_not_pyramid():
    stub, calls, _ = _bar_stub()
    _on_bar(stub, _bar(102.0, 98.0, 101.0), SignalDirection.LONG)
    assert calls == [("enter", SignalDirection.LONG, 101.0)]
    stub2, calls2, _ = _bar_stub(long=True)
    _on_bar(stub2, _bar(102.0, 98.0, 101.0), SignalDirection.LONG)
    assert calls2 == [] and stub2.bars_since_entry == 0


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, bars_since_entry=2)
    _on_bar(stub, _bar(101.0, 90.01, 95.0), None)
    assert calls == []
    _on_bar(stub, _bar(101.0, 90.0, 95.0), SignalDirection.SHORT)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert stub.bars_since_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _on_bar(stub, _bar(109.99, 99.0, 105.0), None)
    assert calls == []
    _on_bar(stub, _bar(110.0, 99.0, 105.0), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _on_bar(stub, _bar(101.0, 99.0, 100.0), SignalDirection.LONG)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _on_bar(stub, _bar(101.0, 99.0, 100.0), SignalDirection.LONG)
    assert stub._exit_pending is False and calls[-1] == ("enter", SignalDirection.LONG, 100.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _on_bar(stub, _bar(101.0, 99.0, 100.0), None)
    assert ("close", INSTRUMENT, True) in calls


def test_holding_timer_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, bars_since_entry=4)
    _on_bar(stub, _bar(101.0, 99.0, 100.0), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub.bars_since_entry is None


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageCrossoverReversalConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.00186},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_period": 20},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
