from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_dual_ema_atr as package
from strategies.dynamic_dual_ema_atr.strategy import DynamicDualEmaAtr
from strategies.dynamic_dual_ema_atr.strategy import DynamicDualEmaAtrConfig
from strategies.dynamic_dual_ema_atr.strategy import bracket_prices
from strategies.dynamic_dual_ema_atr.strategy import ema_crossover_signal


class DynamicDualEmaAtrTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = DynamicDualEmaAtrConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=9,
            slow_ema_period=15,
            atr_period=14,
            risk_reward_ratio=1.5,
            stop_loss_multiplier=1.0,
        )

        strategy = DynamicDualEmaAtr(config)

        self.assertEqual(config.fast_ema_period, 9)
        self.assertEqual(config.slow_ema_period, 15)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.risk_reward_ratio, 1.5)
        self.assertEqual(config.stop_loss_multiplier, 1.0)
        self.assertIsNotNone(strategy)

    def test_signal_preserves_cross_direction_and_close_confirmation(self):
        self.assertEqual(
            ema_crossover_signal(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=102.0,
                slow=101.0,
                close=103.0,
            ),
            (True, False),
        )
        self.assertEqual(
            ema_crossover_signal(
                previous_fast=101.0,
                previous_slow=100.0,
                fast=98.0,
                slow=99.0,
                close=97.0,
            ),
            (False, True),
        )
        self.assertEqual(
            ema_crossover_signal(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=102.0,
                slow=101.0,
                close=101.5,
            ),
            (False, False),
        )

    def test_bracket_prices_match_source_risk_formulas(self):
        self.assertEqual(
            bracket_prices(
                close=100.0,
                atr=4.0,
                stop_loss_multiplier=1.0,
                risk_reward_ratio=1.5,
                is_long=True,
            ),
            (96.0, 106.0),
        )
        self.assertEqual(
            bracket_prices(
                close=100.0,
                atr=4.0,
                stop_loss_multiplier=1.0,
                risk_reward_ratio=1.5,
                is_long=False,
            ),
            (104.0, 94.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicDualEmaAtrConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            }
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, max(config.slow_ema_period, config.atr_period))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DynamicDualEmaAtrConfig])
        self.assertEqual(strategies, [DynamicDualEmaAtr])





# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_dual_ema_atr import strategy as _module
from strategies.dynamic_dual_ema_atr.strategy import DynamicDualEmaAtr as _Strategy
from strategies.dynamic_dual_ema_atr.strategy import DynamicDualEmaAtrConfig as _Config


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_dual_ema_atr.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-dual-ema-atr"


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.3}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}])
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
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(1.0 * 1860.175, rel=1e-5)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_multiplier"]["constraints"]["minimum"] > 0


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


def _ema_stub(signal=(False, False), **kwargs):
    stub, calls, state = _order_stub(**kwargs)
    stub._update = lambda bar: signal
    stub.atr = _NS(value=4.0)
    stub._has_inflight_orders = lambda: False
    stub._restart_guard = lambda close: False
    stub._enter_with_bracket = lambda side, close, atr: calls.append(("enter", side, close, atr)) or True
    stub._has_pending = _MethodType(_Strategy._has_pending, stub)
    stub.cache.orders_open = lambda **kw: [object()] if state["pending"] else []
    stub.cache.orders_inflight = lambda **kw: []
    return stub, calls, state


def test_v3_reversal_cancels_bracket_closes_first_and_opens_only_when_flat():
    stub, calls, state = _ema_stub(signal=(False, True), long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0, 4.0)
    event = _NS(instrument_id=_INSTRUMENT)
    _Strategy.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]  # old side still open
    state["positions"] = []
    state["pending"] = True
    stub._deferred_entry = (_Side.SELL, 100.0, 4.0)
    _Strategy.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    state["pending"] = False
    stub._deferred_entry = (_Side.SELL, 100.0, 4.0)
    _Strategy.on_position_closed(stub, event)
    assert calls[-1] == ("enter", _Side.SELL, 100.0, 4.0)


def test_v3_flat_signal_enters_and_same_side_holds():
    stub, calls, _ = _ema_stub(signal=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0, 4.0)]
    stub2, calls2, _ = _ema_stub(signal=(True, False), long=True)
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_v3_bracket_uses_managed_quantity_and_reduce_only_children():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.objects import Price, Quantity
    from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs

    stub, _, _ = _ema_stub()
    submitted = []
    stub.config.instrument_id = InstrumentId.from_str(_INSTRUMENT)
    stub.instrument = _NS(make_price=lambda p: Price(p, 2))
    stub.order_factory = OrderFactory(trader_id=TestIdStubs.trader_id(),
                                      strategy_id=TestIdStubs.strategy_id(), clock=TestClock())
    stub.submit_order_list = submitted.append
    stub._qty = lambda price: None
    assert _Strategy._enter_with_bracket(stub, side=_Side.BUY, close=100.0, atr=4.0) is False
    assert submitted == []
    stub._qty = lambda price: Quantity.from_str("2.50")
    assert _Strategy._enter_with_bracket(stub, side=_Side.BUY, close=100.0, atr=4.0) is True
    entry, *children = submitted[0].orders
    assert entry.quantity == Quantity.from_str("2.50") and not entry.is_reduce_only
    assert all(child.is_reduce_only for child in children)
    prices = sorted(float(getattr(c, "trigger_price", None) or c.price) for c in children)
    assert prices == [96.0, 106.0]


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None, atr_ready=True,
                  flat=False):
    calls = []
    position = _NS(avg_px_open=100.0, is_long=long, quantity=2.0)
    stub = _NS(
        id="S-1", _exit_pending=False, _deferred_entry=None,
        atr=_NS(initialized=atr_ready, value=4.0),
        config=_NS(instrument_id=_INSTRUMENT, stop_loss_multiplier=1.0, risk_reward_ratio=1.5),
        instrument=_NS(make_price=lambda p: p),
        portfolio=_NS(is_net_long=lambda i: long and not flat,
                      is_net_short=lambda i: not long and not flat),
        cache=_NS(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=_NS(stop_market=lambda **kw: ("stop", kw), limit=lambda **kw: ("limit", kw)),
        submit_order=calls.append,
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _has_pending=lambda: True,
    )
    stub._latch_exit = _MethodType(_Strategy._latch_exit, stub)
    return stub, calls


def test_v3_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    stub, calls = _restart_stub(long=True)
    assert _Strategy._restart_guard(stub, 99.0) is False
    (kind, stop), (_, target) = calls
    assert kind == "stop" and stop["trigger_price"] == 96.0 and stop["reduce_only"] is True
    assert stop["order_side"] == _Side.SELL and stop["quantity"] == 2.0
    assert target["price"] == 106.0 and target["reduce_only"] is True
    resting = _NS(is_reduce_only=True, order_type=_module.OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert _Strategy._restart_guard(present[0], 99.0) is False and present[1] == []
    orphan = _NS(is_reduce_only=True, order_type=_module.OrderType.LIMIT)
    flat, flat_calls = _restart_stub(orders=[orphan], flat=True)
    assert _Strategy._restart_guard(flat, 99.0) is False
    assert flat_calls == [("cancel_order", orphan)]


@_pytest.mark.parametrize("kwargs, close", [
    ({"positions": []}, 99.0), ({"atr_ready": False}, 99.0), ({}, 96.0),
])
def test_v3_restart_without_record_atr_or_with_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert _Strategy._restart_guard(stub, close) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
