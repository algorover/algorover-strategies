from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.g_channel_ema_trend_filter import __all__
from strategies.g_channel_ema_trend_filter.strategy import GChannel
from strategies.g_channel_ema_trend_filter.strategy import GChannelEmaTrendFilter
from strategies.g_channel_ema_trend_filter.strategy import GChannelEmaTrendFilterConfig
from strategies.g_channel_ema_trend_filter.strategy import filtered_signal
from strategies.g_channel_ema_trend_filter.strategy import target_position


class GChannelTest(unittest.TestCase):
    def test_first_value_matches_pine_nz_initialization(self) -> None:
        channel = GChannel(100)
        value = channel.update_raw(100.0)
        self.assertEqual(value.upper, 100.0)
        self.assertEqual(value.lower, 0.0)
        self.assertIsNone(value.bullish)

    def test_crossovers_switch_and_retain_the_regime(self) -> None:
        channel = GChannel(2)
        channel.update_raw(10.0)
        channel.update_raw(0.0)
        bullish = channel.update_raw(6.0)
        retained = channel.update_raw(7.0)
        bearish = channel.update_raw(0.0)
        self.assertTrue(bullish.bullish)
        self.assertTrue(retained.bullish)
        self.assertFalse(bearish.bullish)

    def test_reset_restores_pine_initial_state(self) -> None:
        channel = GChannel(10)
        channel.update_raw(50.0)
        channel.reset()
        value = channel.update_raw(25.0)
        self.assertEqual((value.upper, value.lower, value.bullish), (25.0, 0.0, None))


class SignalAndPositionTest(unittest.TestCase):
    def test_long_requires_bullish_regime_below_ema(self) -> None:
        self.assertEqual(filtered_signal(True, 99.0, 100.0), "LONG")
        self.assertIsNone(filtered_signal(True, 100.0, 100.0))
        self.assertIsNone(filtered_signal(False, 99.0, 100.0))

    def test_short_requires_bearish_regime_above_ema(self) -> None:
        self.assertEqual(filtered_signal(False, 101.0, 100.0), "SHORT")
        self.assertIsNone(filtered_signal(False, 100.0, 100.0))
        self.assertIsNone(filtered_signal(True, 101.0, 100.0))

    def test_entry_reverses_and_no_signal_keeps_the_position(self) -> None:
        self.assertEqual(target_position(-1, "LONG"), 1)
        self.assertEqual(target_position(1, "SHORT"), -1)
        self.assertEqual(target_position(1, None), 1)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["GChannelEmaTrendFilter", "GChannelEmaTrendFilterConfig"])
        self.assertTrue(issubclass(GChannelEmaTrendFilterConfig, StrategyConfig))
        self.assertTrue(issubclass(GChannelEmaTrendFilter, Strategy))

    def test_local_discovery_resolves_the_package(self) -> None:
        resolved = resolve_strategy(
            "g_channel_ema_trend_filter",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, GChannelEmaTrendFilter)
        self.assertIs(resolved.config_cls, GChannelEmaTrendFilterConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.g_channel_ema_trend_filter import strategy as strategy_module
from strategies.g_channel_ema_trend_filter import (
    GChannelEmaTrendFilter as _Strategy, GChannelEmaTrendFilterConfig as _Config,
)

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "g-channel-ema-trend-filter"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = BarType.from_str("V3TEST-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
SL = 5.0
# bullish=True with close 99 < EMA 100 -> LONG; bullish=False with close 101 > EMA -> SHORT.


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
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=50.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * 10.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 20.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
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
    assert profile["shorting_required"] is True
    # Former fixed 1 BTC at the 63924.6 USDT benchmark-window median close.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(63924.6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.stop_loss_pct == SL
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=SL),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_indicators=lambda close: _NS(bullish=signals),
        ema=_NS(initialized=True, value=100.0),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_long_stop_from_average_entry_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - SL + 0.01, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - SL, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.0 + SL - 0.01, 99.0, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0 + SL, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_recorded_state_is_protected_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.0, 200.0 * (100.0 - SL) / 100.0, 200.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_restart_same_side_signal_does_not_add_to_existing_position():
    stub, calls, _ = _bar_stub(long=True, signals=True)
    _Strategy.on_bar(stub, _market_bar(99.5, 98.5, 99.0))
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(99.5, 98.5, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _Strategy.on_bar(stub, _market_bar(99.5, 98.5, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 99.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=True)
    _Strategy.on_bar(stub, _market_bar(99.5, 98.5, 99.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 99.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 99.0)
    state["positions"] = []
    stub._has_pending_orders = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 99.0)
    stub._has_pending_orders = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 99.0) and stub._deferred_entry is None


def test_flat_entry_no_signal_hold_and_pending_guard():
    stub, calls, _ = _bar_stub(signals=False)
    _Strategy.on_bar(stub, _market_bar(101.5, 100.5, 101.0))
    assert calls == [("enter", _Side.SELL, 101.0)]
    stub2, calls2, _ = _bar_stub(long=True, signals=None)
    _Strategy.on_bar(stub2, _market_bar(101.5, 100.5, 101.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(signals=True, pending=True)
    _Strategy.on_bar(stub3, _market_bar(99.5, 98.5, 99.0))
    assert calls3 == []


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
                                       {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
