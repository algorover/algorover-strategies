from __future__ import annotations

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.e9_shark_32_pattern_breakout import strategy as strategy_module
from strategies.e9_shark_32_pattern_breakout.strategy import E9Shark32PatternBreakoutStrategy
from strategies.e9_shark_32_pattern_breakout.strategy import E9Shark32PatternBreakoutStrategyConfig
from strategies.e9_shark_32_pattern_breakout.strategy import ExitLevels
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.e9_shark_32_pattern_breakout import __all__
from strategies.e9_shark_32_pattern_breakout.strategy import Shark32Model
from strategies.e9_shark_32_pattern_breakout.strategy import build_exit_levels
from strategies.e9_shark_32_pattern_breakout.strategy import exit_touched


class Shark32ModelTest(unittest.TestCase):
    def test_detects_rising_lows_and_falling_highs_and_locks_first_bar(self) -> None:
        model = Shark32Model()
        model.update(12.0, 8.0, 10.0)
        model.update(11.0, 9.0, 10.0)
        decision = model.update(10.0, 9.5, 9.8)

        self.assertTrue(decision.pattern_detected)
        self.assertIsNone(decision.entry_side)
        self.assertEqual(decision.pattern_high, 12.0)
        self.assertEqual(decision.pattern_low, 8.0)
        self.assertEqual(decision.upper_target, 16.0)
        self.assertEqual(decision.lower_target, 4.0)

    def test_rejects_the_opposite_high_and_low_progression(self) -> None:
        model = Shark32Model()
        model.update(10.0, 9.0, 9.5)
        model.update(11.0, 8.0, 9.5)
        decision = model.update(12.0, 7.0, 9.5)
        self.assertFalse(decision.pattern_detected)

    def test_allows_only_one_close_breakout_per_pattern(self) -> None:
        model = Shark32Model()
        model.update(12.0, 8.0, 10.0)
        model.update(11.0, 9.0, 10.0)
        model.update(10.0, 9.5, 9.8)

        self.assertEqual(model.update(13.0, 9.0, 12.5).entry_side, "BUY")
        self.assertIsNone(model.update(14.0, 10.0, 13.0).entry_side)

    def test_new_pattern_resets_trade_flag_and_supports_short_breakout(self) -> None:
        model = Shark32Model()
        model.update(12.0, 8.0, 10.0)
        model.update(11.0, 9.0, 10.0)
        model.update(10.0, 9.5, 9.8)
        model.update(13.0, 9.0, 12.5)
        model.update(12.0, 10.0, 11.0)
        pattern = model.update(11.0, 10.5, 10.5)

        self.assertTrue(pattern.pattern_detected)
        self.assertFalse(model.trade_taken)
        self.assertEqual(model.update(10.0, 8.5, 8.5).entry_side, "SELL")


class ExitBehaviorTest(unittest.TestCase):
    def test_long_exit_uses_upper_target_and_close_relative_stop(self) -> None:
        levels = build_exit_levels("LONG", 100.0, 120.0, 80.0, 1.0, 1.0)
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.limit_price, 120.0)
        self.assertEqual(levels.stop_price, 99.0)
        self.assertTrue(exit_touched("LONG", levels, 120.0, 100.0))
        self.assertTrue(exit_touched("LONG", levels, 110.0, 99.0))

    def test_short_exit_uses_lower_target_and_close_relative_stop(self) -> None:
        levels = build_exit_levels("SHORT", 100.0, 120.0, 80.0, 1.0, 1.0)
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.limit_price, 80.0)
        self.assertEqual(levels.stop_price, 101.0)
        self.assertTrue(exit_touched("SHORT", levels, 100.0, 80.0))
        self.assertTrue(exit_touched("SHORT", levels, 101.0, 90.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.e9_shark_32_pattern_breakout as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_and_marketplace_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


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
        result = E9Shark32PatternBreakoutStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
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


def _decision(entry_side=None):
    return strategy_module.Shark32Decision(
        pattern_detected=False, entry_side=entry_side, pattern_high=110.0, pattern_low=90.0,
        upper_target=130.0, lower_target=70.0,
    )


def _bar_stub(*, long=False, short=False, pending=False, entry_side=None, active_exit=None,
              avg_px_open=100.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, long_stop_loss_pct=1.0,
                               short_stop_loss_pct=1.5, stop_loss_pct=10.0),
        model=SimpleNamespace(update=lambda h, l, c: _decision(entry_side)),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _active_exit=active_exit, _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_position_side", "_entry_stop_hit"):
        setattr(stub, name, MethodType(getattr(E9Shark32PatternBreakoutStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _process(stub, bar):
    E9Shark32PatternBreakoutStrategy._process_bar(stub, bar, allow_orders=True)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, entry_side="BUY", avg_px_open=105.0)
    _process(stub, _market_bar(112.0, 100.0, 111.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("BUY", 111.0)
    state.update(short=False, positions=[])
    E9Shark32PatternBreakoutStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "BUY", 111.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, state = _bar_stub(short=True, entry_side="BUY", avg_px_open=105.0)
    _process(stub, _market_bar(112.0, 100.0, 111.0))
    E9Shark32PatternBreakoutStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, entry_side="BUY", avg_px_open=105.0)
    _process(stub2, _market_bar(112.0, 100.0, 111.0))
    state2.update(short=False, positions=[], pending=True)
    E9Shark32PatternBreakoutStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_touch_cancels_and_latches_reduce_only_close():
    stub, calls, state = _bar_stub(long=True, active_exit=ExitLevels(limit_price=130.0, stop_price=99.0))
    _process(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still open on the next bar: keep closing, never enter.
    stub.model = SimpleNamespace(update=lambda h, l, c: _decision("SELL"))
    _process(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, entry_side="BUY")
    stub._exit_pending = True
    _process(stub, _market_bar(112.0, 100.0, 111.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _process(stub, _market_bar(112.0, 100.0, 111.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "BUY", 111.0)


def test_stop_not_touched_keeps_position_and_refreshes_close_relative_stop():
    stub, calls, _ = _bar_stub(long=True, active_exit=ExitLevels(limit_price=130.0, stop_price=99.0))
    _process(stub, _market_bar(101.0, 99.01, 100.0))
    assert calls == []
    assert stub._active_exit.stop_price == pytest.approx(99.0)


def test_long_entry_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, entry_side="BUY", avg_px_open=100.0)
    _process(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    _process(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_entry_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, entry_side="SELL", avg_px_open=100.0)
    _process(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    _process(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, state = _bar_stub(long=True)
    state["positions"] = []
    _process(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_same_side_breakout_does_not_add():
    stub, calls, _ = _bar_stub(long=True, entry_side="BUY")
    _process(stub, _market_bar(112.0, 100.0, 111.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return E9Shark32PatternBreakoutStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8, "max_total_exposure_fraction": 0.7},
    {"max_total_exposure_fraction": 1.5},
    {"long_stop_loss_pct": 0.05},
    {"short_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        E9Shark32PatternBreakoutStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = E9Shark32PatternBreakoutStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 BTC at the 63924.6 median close over (10000 x 10).
    assert strategy.config.order_fraction == pytest.approx(63924.6 / 100000.0, abs=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("long_stop_loss_pct", "short_stop_loss_pct", "stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    entry_stop = [c for c in manifest["risk_controls"] if c["id"] == "entry_percent_stop_loss"]
    assert entry_stop and entry_stop[0]["loss_exit"] is True
    assert preset["strategy"]["stop_loss_pct"] == 10.0


if __name__ == "__main__":
    unittest.main()
