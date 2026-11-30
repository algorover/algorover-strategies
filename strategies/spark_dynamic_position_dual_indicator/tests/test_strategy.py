from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.spark_dynamic_position_dual_indicator as strategy_package
from strategies.spark_dynamic_position_dual_indicator.strategy import SparkDynamicPositionDualIndicator
from strategies.spark_dynamic_position_dual_indicator.strategy import SparkDynamicPositionDualIndicatorConfig
from strategies.spark_dynamic_position_dual_indicator.strategy import TrendFlowState
from strategies.spark_dynamic_position_dual_indicator.strategy import bars_since_reference
from strategies.spark_dynamic_position_dual_indicator.strategy import entry_signals
from strategies.spark_dynamic_position_dual_indicator.strategy import exit_levels
from strategies.spark_dynamic_position_dual_indicator.strategy import exit_was_hit
from strategies.spark_dynamic_position_dual_indicator.strategy import update_trend_flow


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class SourceBehaviorTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = SparkDynamicPositionDualIndicatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.1,
            use_fixed_tp_sl=1,
            fixed_take_profit_pct=2.0,
            fixed_stop_loss_pct=1.0,
            min_bars_enabled=True,
            min_bars_between_trades=5,
            trading_direction="Both",
            atr_length_1=7,
            atr_multiplier_1=4.0,
            atr_length_2=14,
            atr_multiplier_2=3.618,
            atr_length_3=21,
            atr_multiplier_3=3.5,
            atr_length_4=28,
            atr_multiplier_4=3.382,
            rsi_length=14,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            warmup_days=17,
        )
        self.assertIsInstance(
            SparkDynamicPositionDualIndicator(config),
            SparkDynamicPositionDualIndicator,
        )

    def test_trend_flow_ratchets_bands_and_preserves_ordered_direction(self):
        previous = TrendFlowState(95.0, 105.0, -1, 100.0)
        state = update_trend_flow(106.0, 108.0, 104.0, 2.0, 3.0, previous)
        self.assertEqual(state.upper_support, 100.0)
        self.assertEqual(state.lower_resistance, 112.0)
        self.assertEqual(state.direction, 1)

    def test_pine_barssince_remains_undefined_until_first_reference(self):
        self.assertIsNone(bars_since_reference(None, False))
        self.assertEqual(bars_since_reference(None, True), 0)
        self.assertEqual(bars_since_reference(4, False), 5)

    def test_both_direction_uses_short_trend_as_spacing_reference(self):
        directions = (-1, -1, -1, -1)
        current_count = bars_since_reference(8, True)
        self.assertEqual(current_count, 0)
        self.assertEqual(
            entry_signals(directions, 80.0, 30.0, 70.0, "Both", True, current_count, 5),
            (False, False),
        )
        self.assertEqual(
            entry_signals((1, 1, 1, 1), 50.0, 30.0, 70.0, "Both", True, 5, 5),
            (True, False),
        )

    def test_rsi_extremes_are_level_conditions_not_crosses(self):
        neutral_trends = (1, -1, 1, -1)
        self.assertEqual(
            entry_signals(neutral_trends, 29.9, 30.0, 70.0, "Both", True, 5, 5),
            (True, False),
        )
        self.assertEqual(
            entry_signals(neutral_trends, 70.1, 30.0, 70.0, "Both", True, 5, 5),
            (False, True),
        )

    def test_close_derived_exit_levels_and_touches(self):
        long_target, long_stop = exit_levels(100.0, True, 2.0, 1.0)
        short_target, short_stop = exit_levels(100.0, False, 2.0, 1.0)
        self.assertEqual((long_target, long_stop), (102.0, 99.0))
        self.assertEqual((short_target, short_stop), (98.0, 101.0))
        self.assertTrue(exit_was_hit(102.0, 100.0, True, long_target, long_stop))
        self.assertTrue(exit_was_hit(100.0, 98.0, False, short_target, short_stop))


class PackageContractTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [SparkDynamicPositionDualIndicatorConfig])
        self.assertEqual(strategies, [SparkDynamicPositionDualIndicator])

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = SparkDynamicPositionDualIndicatorConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(float(config.rsi_oversold), float(config.rsi_overbought))
        self.assertFalse(payload["backtest"]["download"])

    def test_marketplace_benchmark_uses_default_preset_when_present(self):
        manifest = json.loads((PACKAGE_DIR / "marketplace.json").read_text())
        if manifest.get("benchmark"):
            self.assertEqual(manifest["benchmark"]["preset"], "default")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.spark_dynamic_position_dual_indicator import strategy as _module
from strategies.spark_dynamic_position_dual_indicator.strategy import SparkDynamicPositionDualIndicator as _Strategy
from strategies.spark_dynamic_position_dual_indicator.strategy import SparkDynamicPositionDualIndicatorConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "spark-dynamic-position-dual-indicator"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.2},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.1},
    {'leverage': 0.5},
    {'fixed_stop_loss_pct': 0.05},
    {'fixed_stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["fixed_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- reversal, stop, restart and latch behaviour -----------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"
_LONG = ((1, 1, 1, 1), 50.0)
_SHORT = ((-1, -1, -1, -1), 50.0)
_NONE = ((1, -1, 1, -1), 50.0)


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", fixed_stop_loss_pct=5.0,
                   fixed_take_profit_pct=50.0, rsi_oversold=30.0, rsi_overbought=70.0,
                   trading_direction="Both", min_bars_enabled=False, min_bars_between_trades=5),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None, _bars_since=None,
        _target_price=None, _stop_price=None,
        _update_state=lambda bar: live["signal"],
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open_or_reverse",
                 "_active_exit_hit", "_clear_exit_levels"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def test_flat_signal_enters_and_sets_source_levels():
    stub, calls, _ = _stub(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]
    assert stub._target_price == pytest.approx(150.0) and stub._stop_price == pytest.approx(95.0)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # flat but pending -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [] and stub._deferred_entry is None


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(low=95.01))
    assert calls == []
    live["signal"] = _LONG
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(high=104.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_fill_stop_bounds_loss_after_source_levels_reanchor():
    stub, calls, _ = _stub(long=True, avg=100.0)
    stub._target_price, stub._stop_price = 200.0, 90.0  # re-anchored lower by a repeat signal
    _Strategy.on_bar(stub, _mbar(high=96.0, low=94.0, close=95.0))
    assert calls == [("cancel",), ("close", True)]


def test_source_close_level_exit_still_closes_reduce_only():
    stub, calls, _ = _stub(long=True, avg=100.0)
    stub._target_price, stub._stop_price = 102.0, 99.0
    _Strategy.on_bar(stub, _mbar(high=102.5, low=99.5, close=102.0))
    assert calls == [("close", True)] and stub._target_price is None


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
