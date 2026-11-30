from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_reverse_buy_sell as package
from strategies.ema_reverse_buy_sell.strategy import EmaReverseBuySell
from strategies.ema_reverse_buy_sell.strategy import EmaReverseBuySellConfig
from strategies.ema_reverse_buy_sell.strategy import PineEma
from strategies.ema_reverse_buy_sell.strategy import WilderAtr
from strategies.ema_reverse_buy_sell.strategy import evaluate_signals
from strategies.ema_reverse_buy_sell.strategy import protective_levels


class EmaReverseBuySellTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self):
        config = EmaReverseBuySellConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.atr_multiplier, 2.0)
        self.assertEqual(config.fast_ema_period, 21)
        self.assertEqual(config.slow_ema_period, 55)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.warmup_days, 60)
        self.assertIsNotNone(EmaReverseBuySell(config))

    def test_ema_uses_pine_first_value_seed(self):
        ema = PineEma(period=3)

        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)

    def test_wilder_atr_uses_sma_seed_then_rma(self):
        atr = WilderAtr(period=2)

        self.assertIsNone(atr.update(10.0, 8.0, 9.0))
        self.assertEqual(atr.update(13.0, 9.0, 12.0), 3.0)
        self.assertEqual(atr.update(14.0, 10.0, 11.0), 3.5)

    def test_long_signal_preserves_pullback_direction_and_flat_filter(self):
        signal = evaluate_signals(
            open_price=105.0,
            close=103.0,
            fast_ema=102.0,
            slow_ema=100.0,
            atr=1.5,
        )

        self.assertTrue(signal.long_entry)
        self.assertFalse(signal.short_entry)

    def test_short_signal_preserves_rebound_direction_and_flat_filter(self):
        signal = evaluate_signals(
            open_price=95.0,
            close=97.0,
            fast_ema=98.0,
            slow_ema=100.0,
            atr=1.5,
        )

        self.assertFalse(signal.long_entry)
        self.assertTrue(signal.short_entry)

    def test_signal_comparisons_are_strict(self):
        signal = evaluate_signals(
            open_price=101.0,
            close=100.0,
            fast_ema=101.0,
            slow_ema=100.0,
            atr=1.0,
        )

        self.assertFalse(signal.long_entry)
        self.assertFalse(signal.short_entry)

    def test_protective_levels_are_symmetric_for_both_sides(self):
        self.assertEqual(
            protective_levels(
                average_entry=100.0,
                atr=3.0,
                atr_multiplier=2.0,
                is_long=True,
            ),
            (94.0, 106.0),
        )
        self.assertEqual(
            protective_levels(
                average_entry=100.0,
                atr=3.0,
                atr_multiplier=2.0,
                is_long=False,
            ),
            (106.0, 94.0),
        )

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [EmaReverseBuySellConfig])
        self.assertEqual(strategies, [EmaReverseBuySell])


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _OrderSide

from strategies.ema_reverse_buy_sell import strategy as _module
from strategies.ema_reverse_buy_sell.strategy import EmaReverseBuySell as _Strategy
from strategies.ema_reverse_buy_sell.strategy import EmaReverseBuySellConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ema-reverse-buy-sell"
_SIZER = "_qty"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    assert "notional_fraction" not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["shorting_required"] is True
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _sizing_strategy(**config):
    values = dict(
        instrument_id="TEST-PERP.BINANCE",
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_equivalent_leverage=5.0,
        max_total_exposure_fraction=0.4,
    )
    values.update(config)
    return _NS(
        config=_NS(**values),
        portfolio=object(),
        cache=object(),
        instrument=_NS(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


@_pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_v3_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
    assert float(quantity) == _pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0), abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    assert event["context"]["target_notional"] == _pytest.approx(30000.0 * leverage)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == _SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert len(calls) == 1
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    attributes = {node.attr for node in _ast.walk(tree) if isinstance(node, _ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# ------------------------------------------------------------ order-path harness


def _hbar(*, open_=100.0, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _BASE_ATTRS():
    return {}


class _Order:
    _next = 0

    def __init__(self, kind, **kw):
        _Order._next += 1
        self.kind = kind
        self.client_order_id = f"O-{_Order._next}"
        self.status_open = True
        self.__dict__.update(kw)

    @property
    def is_open(self):
        return self.status_open


def _rb(*, long=False, short=False, qty=1.0, avg=100.0, atr=5.0, open_orders=(), **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(positions=positions, orders=list(open_orders))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(multiplier=1.0, make_price=lambda value: value),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(
            limit=lambda **kw: _Order("limit", **kw),
            stop_market=lambda **kw: _Order("stop_market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        modify_order=lambda order, **kw: calls.append(("modify", order, kw)),
        cancel_order=lambda order: calls.append(("cancel", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        fast_ema=_NS(value=None),
        slow_ema=_NS(value=100.0),
        _latest_atr=atr,
        _entry_order=None,
        _exit_order=None,
        _stop_order=None,
        _take_order=None,
        _intent=None,
        _exit_pending=False,
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
        elif isinstance(value, staticmethod):
            setattr(strategy, name, value.__func__)
    strategy._update = lambda bar: None
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _signal(strategy, long=False, short=False):
    from strategies.ema_reverse_buy_sell.strategy import SignalState
    strategy._update = lambda bar: SignalState(long_entry=long, short_entry=short)


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.8, "max_total_exposure_fraction": 0.77},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"atr_multiplier": 0.05},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_order_fraction_maps_legacy_btc_quantity_at_median_price():
    strategy = _v3_preset()["strategy"]
    assert strategy["order_fraction"] == _pytest.approx(1.0 * 63939.3 / 100000.0, abs=1e-4)
    assert "trade_size" not in strategy


def test_v3_flat_signal_sizes_one_limit_entry_at_slow_ema():
    strategy, calls, _ = _rb()
    _signal(strategy, long=True)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    (order,) = _submitted(calls)
    assert order.kind == "limit" and order.order_side == _OrderSide.BUY
    assert order.quantity == 3.0 and order.price == 100.0
    assert strategy._intent is None


def test_v3_new_signal_cancels_and_resizes_entry_instead_of_modifying():
    strategy, calls, state = _rb()
    _signal(strategy, long=True)
    strategy.on_bar(_hbar())
    first = strategy._entry_order
    state.orders = [first]
    calls.clear()
    strategy.slow_ema.value = 99.0
    strategy.on_bar(_hbar())
    assert calls == [("cancel", first)]
    assert not [call for call in calls if call[0] == "modify"]
    getattr(strategy, _SIZER).assert_called_once()
    first.status_open = False
    state.orders = []
    strategy.on_order_canceled(_NS(client_order_id=first.client_order_id))
    assert _submitted(calls)[-1].price == 99.0
    assert getattr(strategy, _SIZER).call_count == 2


def test_v3_pending_protective_orders_block_flat_opening():
    strategy, calls, _ = _rb(open_orders=[object()])
    _signal(strategy, short=True)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []
    assert strategy._intent == (_OrderSide.SELL, 100.0)


def test_v3_same_side_signal_never_adds_to_position():
    strategy, calls, _ = _rb(long=True)
    _signal(strategy, long=True)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert [order.kind for order in _submitted(calls)] == ["stop_market", "limit"]
    assert all(order.reduce_only for order in _submitted(calls))


def test_v3_reversal_closes_reduce_only_first_and_opens_only_when_flat():
    strategy, calls, state = _rb(long=True, qty=2.0, avg=100.0)
    _signal(strategy, short=True)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    exit_order = strategy._exit_order
    assert exit_order.reduce_only and exit_order.order_side == _OrderSide.SELL
    assert exit_order.quantity == 2.0 and exit_order.price == 100.0
    stop, take = strategy._stop_order, strategy._take_order
    # Reversal close fills: position flat, protective siblings still canceling.
    exit_order.status_open = False
    state.positions, state.orders = [], [stop, take]
    strategy.on_order_filled(_NS(client_order_id=exit_order.client_order_id))
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(_NS(client_order_id=stop.client_order_id))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    entry = _submitted(calls)[-1]
    assert entry.order_side == _OrderSide.SELL and not getattr(entry, "reduce_only", False)


def test_v3_stop_fill_drops_pending_reversal():
    strategy, calls, state = _rb(long=True)
    _signal(strategy, short=True)
    strategy.on_bar(_hbar())
    stop, exit_order = strategy._stop_order, strategy._exit_order
    strategy.on_order_filled(_NS(client_order_id=stop.client_order_id))
    assert strategy._intent is None
    assert ("cancel", exit_order) in calls
    state.positions, state.orders = [], []
    exit_order.status_open = False
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_rebuilds_atr_stop_from_average_fill():
    strategy, calls, _ = _rb(long=True, avg=200.0, atr=5.0)
    _signal(strategy)
    strategy.on_bar(_hbar())
    stop, take = _submitted(calls)
    assert stop.kind == "stop_market" and stop.reduce_only and stop.trigger_price == 190.0
    assert take.kind == "limit" and take.reduce_only and take.price == 210.0
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_without_atr_closes_through_latch_until_flat():
    strategy, calls, state = _rb(short=True, atr=None)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    _signal(strategy, long=True)
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.positions = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _rb(long=True)
    strategy._intent = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._intent is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
