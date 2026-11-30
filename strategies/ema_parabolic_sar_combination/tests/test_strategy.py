import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_parabolic_sar_combination import EmaParabolicSarCombination
from strategies.ema_parabolic_sar_combination import EmaParabolicSarCombinationConfig
from strategies.ema_parabolic_sar_combination.strategy import _ExponentialMovingAverage
from strategies.ema_parabolic_sar_combination.strategy import _ParabolicSar
from strategies.ema_parabolic_sar_combination.strategy import _bar_decision
from strategies.ema_parabolic_sar_combination.strategy import _is_after_daily_cutoff
from strategies.ema_parabolic_sar_combination.strategy import _protective_stop_trigger


class IndicatorTests(unittest.TestCase):
    def test_ema_uses_pine_seed_and_period_warmup(self):
        ema = _ExponentialMovingAverage(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(12.0), 11.0)
        self.assertFalse(ema.initialized)
        self.assertEqual(ema.update(14.0), 12.5)
        self.assertTrue(ema.initialized)

    def test_sar_initializes_and_advances(self):
        sar = _ParabolicSar(0.02, 0.02, 0.2)
        self.assertIsNone(sar.update(11.0, 9.0, 10.0))
        self.assertEqual(sar.update(12.0, 10.0, 11.0), 9.0)
        self.assertEqual(sar.update(13.0, 11.0, 12.0), 9.0)
        self.assertGreater(sar.update(14.0, 12.0, 13.0), 9.0)


class SignalTests(unittest.TestCase):
    def test_cross_up_requires_close_above_sar(self):
        decision = _bar_decision(9.0, 10.0, 11.0, 10.0, 12.0, 8.0)
        self.assertEqual(decision.entry_side, OrderSide.BUY)
        self.assertFalse(decision.exit_long)
        self.assertTrue(decision.exit_short)

    def test_cross_down_requires_close_below_sar(self):
        decision = _bar_decision(11.0, 10.0, 9.0, 10.0, 8.0, 12.0)
        self.assertEqual(decision.entry_side, OrderSide.SELL)
        self.assertTrue(decision.exit_long)
        self.assertFalse(decision.exit_short)

    def test_sar_location_blocks_unconfirmed_cross(self):
        decision = _bar_decision(9.0, 10.0, 11.0, 10.0, 8.0, 12.0)
        self.assertIsNone(decision.entry_side)
        self.assertTrue(decision.exit_long)

    def test_daily_cutoff_uses_utc_event_time(self):
        before = int(datetime(2026, 8, 13, 15, 14, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        at_cutoff = int(datetime(2026, 8, 13, 15, 15, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        self.assertFalse(_is_after_daily_cutoff(before))
        self.assertTrue(_is_after_daily_cutoff(at_cutoff))

    def test_fixed_stop_is_83_ticks_from_each_close(self):
        self.assertEqual(_protective_stop_trigger(100.0, 0.1, 83, 1.0), 91.7)
        self.assertEqual(_protective_stop_trigger(100.0, 0.1, 83, -1.0), 108.3)


class PackageTests(unittest.TestCase):
    def test_config_defaults_match_fmz_source(self):
        config = EmaParabolicSarCombinationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaParabolicSarCombination(config)
        self.assertEqual(config.ema_short_period, 8)
        self.assertEqual(config.ema_long_period, 21)
        self.assertEqual(config.sar_increment, 0.02)
        self.assertEqual(config.fixed_stop_ticks, 83)
        self.assertIsInstance(strategy, EmaParabolicSarCombination)

    def test_rejects_inverted_ema_periods(self):
        config = EmaParabolicSarCombinationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_short_period=21,
            ema_long_period=8,
        )
        with self.assertRaisesRegex(ValueError, "ema_short_period"):
            EmaParabolicSarCombination(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_parabolic_sar_combination import strategy as strategy_module
from strategies.ema_parabolic_sar_combination import EmaParabolicSarCombination as _Strategy, EmaParabolicSarCombinationConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-parabolic-sar-combination"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    # Both legs round down to 0.01 independently, so doubling can differ by up to 0.02.
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


from strategies.ema_parabolic_sar_combination.strategy import _BarDecision

CUTOFF_TS = int(datetime(2026, 8, 13, 16, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
NO_SIGNAL = _BarDecision(entry_side=None, exit_long=False, exit_short=False)


def _market_bar(high, low, close, ts=0):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=ts)


def _bar_stub(*, net=0.0, pending=False, decision=NO_SIGNAL, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if net else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, stop_loss_pct=3.0),
        portfolio=_NS(net_position=lambda i: net),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _protective_stop=None, _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: decision,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _cancel_protective_stop=lambda: calls.append(("cancel_stop",)),
        _refresh_protective_stop=lambda close, n: calls.append(("refresh_stop", close, n)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_percent_stop_from_average_entry_latches_reduce_only():
    stub, calls, _ = _bar_stub(net=1.0, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.5, 97.01, 99.0))
    assert calls == [("refresh_stop", 99.0, 1.0)]
    stub2, calls2, _ = _bar_stub(net=1.0, avg_px_open=100.0,
                                 decision=_BarDecision(OrderSide.SELL, True, False))
    _Strategy.on_bar(stub2, _market_bar(100.5, 97.0, 99.0))
    assert calls2 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub2._exit_pending is True and stub2._deferred_entry is None
    stub3, calls3, _ = _bar_stub(net=-1.0, avg_px_open=100.0)
    _Strategy.on_bar(stub3, _market_bar(103.0, 99.0, 100.0))
    assert calls3 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_recorded_state_is_protected():
    # The stop is rebuilt from the cached avg_px_open; a net position without a record exits.
    stub, calls, _ = _bar_stub(net=2.0, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.0, 194.0, 196.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(net=1.0, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, decision=_BarDecision(OrderSide.BUY, False, True))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(net=-1.0, decision=_BarDecision(OrderSide.BUY, False, True))
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel_stop",), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_flat_entry_sar_exit_cutoff_and_pending_guard():
    stub, calls, _ = _bar_stub(decision=_BarDecision(OrderSide.SELL, True, False))
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel_stop",), ("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(pending=True, decision=_BarDecision(OrderSide.SELL, True, False))
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == [("cancel_stop",)]
    stub3, calls3, _ = _bar_stub(net=1.0, decision=_BarDecision(None, True, False))
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == [("cancel_stop",), ("close", V3_INSTRUMENT, True)]
    stub4, calls4, _ = _bar_stub(net=1.0, decision=_BarDecision(OrderSide.BUY, False, True))
    _Strategy.on_bar(stub4, _market_bar(100.1, 99.9, 100.0, ts=CUTOFF_TS))
    assert calls4 == [("cancel_stop",), ("close", V3_INSTRUMENT, True)]


def test_protective_stop_is_reduce_only():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    stops = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Attribute) and n.func.attr == "stop_market"]
    assert stops
    for call in stops:
        assert any(k.arg == "reduce_only" and getattr(k.value, "value", None) is True
                   for k in call.keywords)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"ema_short_period": 40},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
