from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_cloud_trend_atr_stop_loss import __all__
from strategies.dynamic_cloud_trend_atr_stop_loss.strategy import (
    DynamicCloudTrendAtrStopLossStrategy,
    DynamicCloudTrendAtrStopLossStrategyConfig,
    evaluate_source_signals,
)


class DynamicCloudTrendAtrStopLossTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicCloudTrendAtrStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str("TRBUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("TRBUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            conversion_period=9,
            base_period=26,
            senkou_b_period=52,
            displacement=26,
            atr_period=14,
            atr_multiplier=1.5,
            warmup_days=3,
        )
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.senkou_b_period, 52)
        self.assertEqual(config.displacement, 26)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_multiplier, 1.5)

    def test_long_entry_preserves_literal_lagging_close_direction(self) -> None:
        highs = [20.0] * 43 + [15.0] * 9
        lows = [0.0] * 43 + [12.0] * 9
        closes = [20.0] * 26 + [5.0] * 25 + [14.0]
        entry, exit_long, exit_short, atr = evaluate_source_signals(
            highs=highs,
            lows=lows,
            closes=closes,
            conversion_period=9,
            base_period=26,
            senkou_b_period=52,
            displacement=26,
            atr_period=14,
        )
        self.assertEqual(entry, "LONG")
        self.assertFalse(exit_long)
        self.assertTrue(exit_short)
        self.assertIsNotNone(atr)

    def test_short_entry_preserves_literal_lagging_close_direction(self) -> None:
        highs = [10.0] * 43 + [2.0] * 9
        lows = [0.0] * 43 + [-2.0] * 9
        closes = [-5.0] * 26 + [5.0] * 25 + [-3.0]
        entry, exit_long, exit_short, _ = evaluate_source_signals(
            highs=highs,
            lows=lows,
            closes=closes,
            conversion_period=9,
            base_period=26,
            senkou_b_period=52,
            displacement=26,
            atr_period=14,
        )
        self.assertEqual(entry, "SHORT")
        self.assertTrue(exit_long)
        self.assertFalse(exit_short)

    def test_wilder_atr_uses_source_period(self) -> None:
        highs = [11.0] * 52
        lows = [9.0] * 52
        closes = [10.0] * 52
        _, _, _, atr = evaluate_source_signals(
            highs=highs,
            lows=lows,
            closes=closes,
            conversion_period=9,
            base_period=26,
            senkou_b_period=52,
            displacement=26,
            atr_period=14,
        )
        self.assertEqual(atr, 2.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        DynamicCloudTrendAtrStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            DynamicCloudTrendAtrStopLossStrategy,
            DynamicCloudTrendAtrStopLossStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "DynamicCloudTrendAtrStopLossStrategy",
                "DynamicCloudTrendAtrStopLossStrategyConfig",
            ],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
        )





# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_cloud_trend_atr_stop_loss import strategy as _module
from strategies.dynamic_cloud_trend_atr_stop_loss.strategy import DynamicCloudTrendAtrStopLossStrategy as _Strategy
from strategies.dynamic_cloud_trend_atr_stop_loss.strategy import DynamicCloudTrendAtrStopLossStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-cloud-trend-atr-stop-loss"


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}])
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
    assert cfg.leverage * cfg.order_fraction == _pytest.approx(0.1)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["atr_multiplier"]["constraints"]["minimum"] > 0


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


def _cloud_stub(**kwargs):
    stub, calls, state = _order_stub(**kwargs)
    stub._pending_side = None
    stub._pending_stop_price = None
    stub._entry_order_id = None
    stub._entry_quantity = None
    stub._last_price = 100.0
    stub._last_atr = 2.0
    stub._close_position = lambda: calls.extend([("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)])
    stub._enter = lambda side, stop: calls.append(("enter", side, stop)) or True
    for name in ("_handle_entry", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub.cache.orders_open = lambda **kw: [object()] if state["pending"] else []
    stub.cache.orders_inflight = lambda **kw: []
    return stub, calls, state


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _cloud_stub(short=True)
    _Strategy._handle_entry(stub, _Side.BUY)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    event = _NS(instrument_id=_INSTRUMENT)
    _Strategy.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]  # old side still open
    stub2, calls2, state2 = _cloud_stub(short=True)
    _Strategy._handle_entry(stub2, _Side.BUY)
    state2["positions"] = []
    state2["pending"] = True
    _Strategy.on_position_closed(stub2, event)
    assert not [c for c in calls2 if c[0] == "enter"]  # pending order
    stub3, calls3, state3 = _cloud_stub(short=True)
    _Strategy._handle_entry(stub3, _Side.BUY)
    state3["positions"] = []
    _Strategy.on_position_closed(stub3, event)
    assert calls3[-1] == ("enter", _Side.BUY, 100.0 - 2.0 * stub3.config.atr_multiplier)


def test_v3_flat_entry_goes_through_sizing_and_same_side_holds():
    stub, calls, _ = _cloud_stub()
    _Strategy._handle_entry(stub, _Side.SELL)
    assert calls == [("enter", _Side.SELL, 100.0 + 2.0 * stub.config.atr_multiplier)]
    stub2, calls2, _ = _cloud_stub(long=True)
    _Strategy._handle_entry(stub2, _Side.BUY)
    assert calls2 == []


def test_v3_enter_uses_managed_quantity_or_skips():
    stub, calls, _ = _cloud_stub()
    submitted = []
    stub.instrument = _NS(id=_INSTRUMENT)
    stub.order_factory = _NS(market=lambda i, side, qty: _NS(client_order_id="O-1", qty=qty))
    stub.submit_order = submitted.append
    stub._qty = lambda price: None
    assert _Strategy._enter(stub, _Side.BUY, 95.0) is False and submitted == []
    stub._qty = lambda price: 3.5
    assert _Strategy._enter(stub, _Side.BUY, 95.0) is True
    assert submitted[0].qty == 3.5 and stub._pending_stop_price == 95.0


def test_v3_entry_fill_attaches_reduce_only_stop():
    stub, calls, _ = _cloud_stub()
    submitted = []
    stub._entry_order_id = "O-1"
    stub._entry_quantity = 3.5
    stub._pending_stop_price = 95.0
    stub.instrument = _NS(make_price=lambda p: p)
    stub.order_factory = _NS(stop_market=lambda **kw: kw)
    stub.submit_order = submitted.append
    _Strategy.on_order_filled(stub, _NS(client_order_id="O-1", order_side=_Side.BUY))
    assert submitted == [dict(instrument_id=_INSTRUMENT, order_side=_Side.SELL, quantity=3.5,
                              trigger_price=95.0, trigger_type=_module.TriggerType.LAST_PRICE,
                              reduce_only=True)]


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None, atr=2.0):
    calls = []
    position = _NS(avg_px_open=100.0, is_long=long, quantity=3.5)
    stub = _NS(
        id="S-1", _exit_pending=False, _pending_side=None, _pending_stop_price=None,
        _last_atr=atr,
        config=_NS(instrument_id=_INSTRUMENT, atr_multiplier=1.5),
        instrument=_NS(make_price=lambda p: p),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=_NS(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=_NS(stop_market=lambda **kw: kw),
        submit_order=calls.append,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _has_pending=lambda: True,
    )
    stub._latch_exit = _MethodType(_Strategy._latch_exit, stub)
    return stub, calls


def test_v3_restart_missing_stop_is_resubmitted_from_avg_px_open_and_current_atr():
    stub, calls = _restart_stub(long=True)
    assert _Strategy._restart_guard(stub, 99.0) is False
    assert calls == [dict(instrument_id=_INSTRUMENT, order_side=_Side.SELL, quantity=3.5,
                          trigger_price=97.0, trigger_type=_module.TriggerType.LAST_PRICE,
                          reduce_only=True)]
    resting = _NS(is_reduce_only=True, order_type=_module.OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert _Strategy._restart_guard(present[0], 99.0) is False and present[1] == []


@_pytest.mark.parametrize("kwargs, close", [
    ({"positions": []}, 101.0), ({"atr": None}, 101.0), ({"long": False}, 103.0),
])
def test_v3_restart_without_record_atr_or_with_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert _Strategy._restart_guard(stub, close) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
