from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy

from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import (
    DynamicBuyingSellingVolumeBreakoutStrategy,
)
from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import (
    DynamicBuyingSellingVolumeBreakoutStrategyConfig,
)
from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import _DailySignal
from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import _SignalEngine


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicBuyingSellingVolumeBreakoutStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("dynamic_buying_selling_volume_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DynamicBuyingSellingVolumeBreakoutStrategy)
        self.assertIs(descriptor.config_cls, DynamicBuyingSellingVolumeBreakoutStrategyConfig)

    def test_fmz_defaults_are_constructible_explicitly(self) -> None:
        config = DynamicBuyingSellingVolumeBreakoutStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            volume_timeframe_minutes=60,
            allow_long=True,
            allow_short=False,
            bb_length=20,
            bb_stddev=2.0,
            long_tp_multiplier=100.0,
            long_sl_multiplier=1.0,
            short_tp_multiplier=100.0,
            short_sl_multiplier=5.0,
        )

        self.assertEqual(config.volume_timeframe_minutes, 60)
        self.assertTrue(config.allow_long)
        self.assertFalse(config.allow_short)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_stddev, 2.0)
        self.assertEqual(config.long_tp_multiplier, 100.0)
        self.assertEqual(config.long_sl_multiplier, 1.0)
        self.assertEqual(config.short_tp_multiplier, 100.0)
        self.assertEqual(config.short_sl_multiplier, 5.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(
            DynamicBuyingSellingVolumeBreakoutStrategyConfig,
            payload["strategy"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.warmup_days, 21)

    def test_volume_signal_preserves_dominance_and_breakout_direction(self) -> None:
        engine = _SignalEngine(bb_length=2, bb_stddev=0.1)
        engine._update_volume_signal(10.0, 0.0, 5.0, 10.0)
        signal = engine._update_volume_signal(10.0, 0.0, 10.0, 100.0)

        self.assertTrue(signal.buy_dominant)
        self.assertFalse(signal.sell_dominant)
        self.assertIsNotNone(signal.upper)
        self.assertGreater(signal.minus, signal.upper)

    def test_equal_buying_and_selling_volume_preserves_negative_fmz_value(self) -> None:
        engine = _SignalEngine(bb_length=2, bb_stddev=2.0)

        signal = engine._update_volume_signal(10.0, 0.0, 5.0, 10.0)

        self.assertEqual(signal.minus, -10.0)
        self.assertFalse(signal.buy_dominant)
        self.assertFalse(signal.sell_dominant)

    def test_daily_rollover_uses_last_hour_and_weekly_vwap(self) -> None:
        engine = _SignalEngine(bb_length=2, bb_stddev=0.1)
        engine.update(bar_day=date(2026, 1, 5), high=10.0, low=0.0, close=5.0, volume=10.0)
        engine.update(bar_day=date(2026, 1, 5), high=20.0, low=0.0, close=20.0, volume=100.0)
        result = engine.update(bar_day=date(2026, 1, 6), high=20.0, low=10.0, close=15.0, volume=10.0)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.long_signal)
        self.assertFalse(result.short_signal)

    def test_long_levels_preserve_fmz_percentage_formula(self) -> None:
        config = DynamicBuyingSellingVolumeBreakoutStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        strategy = DynamicBuyingSellingVolumeBreakoutStrategy(config)
        daily = _DailySignal(False, False, 110.0, 90.0, 100.0, 2.0)

        take_profit, stop_loss = strategy._long_levels(daily)

        self.assertEqual(take_profit, 300.0)
        self.assertEqual(stop_loss, 98.0)

    def test_marketplace_keeps_slug(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(marketplace["slug"], "dynamic-buying-selling-volume-breakout-strategy")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)





# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_buying_selling_volume_breakout_strategy import strategy as _module
from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import DynamicBuyingSellingVolumeBreakoutStrategy as _Strategy
from strategies.dynamic_buying_selling_volume_breakout_strategy.strategy import DynamicBuyingSellingVolumeBreakoutStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-buying-selling-volume-breakout-strategy"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.leverage * cfg.order_fraction == _pytest.approx(1.0 * 63924.6 / 100000.0)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _daily(long_signal=False, short_signal=False, close=100.0):
    return _module._DailySignal(long_signal, short_signal, close + 1.0, close - 1.0, close, 2.0)


def _bar_stub(daily=None, **kwargs):
    stub, calls, state = _order_stub(**kwargs)
    stub._update_signals = lambda bar: daily
    stub._long_take_profit = None
    stub._long_stop_loss = None
    stub._submit_entry = lambda side, levels, price: calls.append(("enter", side, price)) or True
    for name in ("_long_exit_triggered", "_long_levels"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_stop_loss_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(daily=_daily(long_signal=True), long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _bar_stub(daily=_daily(long_signal=True), short=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    event = _NS(instrument_id=_INSTRUMENT)
    _Strategy.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]  # still exposed: no entry
    stub2, calls2, state2 = _bar_stub(daily=_daily(long_signal=True), short=True)
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    _Strategy.on_position_closed(stub2, event)
    assert not [c for c in calls2 if c[0] == "enter"]  # pending order: no entry
    stub3, calls3, state3 = _bar_stub(daily=_daily(long_signal=True), short=True)
    _Strategy.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    state3["positions"] = []
    _Strategy.on_position_closed(stub3, event)
    assert calls3[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_short_signal_with_short_disabled_only_closes_long():
    stub, calls, _ = _bar_stub(daily=_daily(short_signal=True), long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)] and stub._deferred_entry is None


def test_v3_flat_long_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(daily=_daily(long_signal=True))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
