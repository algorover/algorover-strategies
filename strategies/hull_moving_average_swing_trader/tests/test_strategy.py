from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.hull_moving_average_swing_trader as strategy_package
from strategies.hull_moving_average_swing_trader.strategy import HullDecision
from strategies.hull_moving_average_swing_trader.strategy import HullSwingSignal
from strategies.hull_moving_average_swing_trader.strategy import pine_round
from strategies.hull_moving_average_swing_trader.strategy import resolve_target
from strategies.hull_moving_average_swing_trader.strategy import weighted_moving_average
from strategies.hull_moving_average_swing_trader import strategy as strategy_module
from strategies.hull_moving_average_swing_trader.strategy import HullMovingAverageSwingTrader

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


class MovingAverageTest(unittest.TestCase):
    def test_pine_round_uses_half_up_for_lengths(self) -> None:
        self.assertEqual(pine_round(52.5), 53)
        self.assertEqual(pine_round(14.49), 14)

    def test_weighted_moving_average_weights_latest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)
        self.assertIsNone(weighted_moving_average([1.0, 2.0], 3))


class HullSwingSignalTest(unittest.TestCase):
    def test_requires_shifted_outer_wma_warmup(self) -> None:
        signal = HullSwingSignal(4)
        self.assertIsNone(signal.update(1.0))
        self.assertIsNone(signal.update(2.0))
        self.assertIsNone(signal.update(3.0))
        self.assertIsNone(signal.update(4.0))
        self.assertIsNone(signal.update(5.0))
        self.assertIsNotNone(signal.update(6.0))

    def test_rising_hull_closes_short_and_preserves_ordered_entries(self) -> None:
        signal = HullSwingSignal(1)
        self.assertIsNone(signal.update(10.0))
        decision = signal.update(20.0)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertFalse(decision.close_long)
        self.assertTrue(decision.close_short)
        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.enter_short)

    def test_falling_hull_closes_long_and_can_enter_short(self) -> None:
        signal = HullSwingSignal(1)
        self.assertIsNone(signal.update(20.0))
        decision = signal.update(19.0)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.close_long)
        self.assertFalse(decision.close_short)
        self.assertFalse(decision.enter_long)
        self.assertTrue(decision.enter_short)

    def test_ordered_actions_flatten_or_reverse_the_current_position(self) -> None:
        close_only = HullDecision(True, False, False, False)
        self.assertEqual(resolve_target("LONG", close_only), "FLAT")
        reverse = HullDecision(True, False, False, True)
        self.assertEqual(resolve_target("LONG", reverse), "SHORT")
        both_entries = HullDecision(False, False, True, True)
        self.assertEqual(resolve_target("FLAT", both_entries), "SHORT")


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exports = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exports if isinstance(value, type) and issubclass(value, StrategyConfig)]
        strategies = [value for value in exports if isinstance(value, type) and issubclass(value, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_are_preserved(self) -> None:
        config = strategy_package.HullMovingAverageSwingTraderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.hull_period, 210)
        self.assertEqual(config.source, "open")
        self.assertEqual(config.warmup_days, 5)
        # Source capital_pct 100 (1x equity) maps to leverage 10 x order_fraction 0.1.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 1.0)


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = HullMovingAverageSwingTrader._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 5.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hull-moving-average-swing-trader"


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


def _bar_stub(*, long=False, short=False, pending=False, decision=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, source="close"),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        signal=SimpleNamespace(update=lambda price: decision),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_target_side", "_set_position"):
        setattr(stub, name, MethodType(getattr(HullMovingAverageSwingTrader, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


LONG_ENTRY = HullDecision(False, True, True, False)
SHORT_ENTRY = HullDecision(True, False, False, True)


def _process(stub, bar):
    HullMovingAverageSwingTrader._process_bar(stub, bar, allow_orders=True)


def test_flat_long_signal_enters_directly():
    stub, calls, _ = _bar_stub(decision=LONG_ENTRY)
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_close_only_signal_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, decision=HullDecision(True, False, False, False))
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, decision=LONG_ENTRY, avg_px_open=99.0)
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    HullMovingAverageSwingTrader.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, decision=LONG_ENTRY, avg_px_open=99.0)
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    HullMovingAverageSwingTrader.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, decision=LONG_ENTRY, avg_px_open=99.0)
    _process(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    HullMovingAverageSwingTrader.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_boundary_long_and_short_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _process(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    _process(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _process(short, _market_bar(104.99, 99.0, 104.0))
    assert short_calls == []
    _process(short, _market_bar(105.0, 99.0, 104.0))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_does_not_reverse_even_with_opposite_signal():
    stub, calls, _ = _bar_stub(long=True, decision=SHORT_ENTRY, avg_px_open=100.0)
    _process(stub, _market_bar(101.0, 94.0, 94.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_cached_average_entry():
    # Fresh instance state (no recorded stop) still protects the recovered position.
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    _process(stub, _market_bar(210.0, 199.0, 205.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, decision=LONG_ENTRY)
    stub._exit_pending = True
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_package.HullMovingAverageSwingTraderConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HullMovingAverageSwingTrader(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HullMovingAverageSwingTrader(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert profile["shorting_required"] is True


if __name__ == "__main__":
    unittest.main()
