import unittest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ichimoku_cloud_quant_scalping_strategy import IchimokuCloudQuantScalping
from strategies.ichimoku_cloud_quant_scalping_strategy import IchimokuCloudQuantScalpingConfig
from strategies.ichimoku_cloud_quant_scalping_strategy.strategy import _DonchianMid
from strategies.ichimoku_cloud_quant_scalping_strategy.strategy import _PineV2Dmi


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return IchimokuCloudQuantScalping(IchimokuCloudQuantScalpingConfig(**values))

    def test_defaults_preserve_fmz_inputs(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.conversion_periods, 7)
        self.assertEqual(strategy.config.base_periods, 26)
        self.assertEqual(strategy.config.lagging_span2_periods, 52)
        self.assertEqual(strategy.config.displacement, 26)
        self.assertEqual(strategy.config.dmi_length, 14)
        self.assertEqual(strategy.config.threshold_input, 20.0)
        self.assertEqual(strategy.config.order_fraction, 0.0007513)
        self.assertEqual(strategy.config.stop_loss_ticks, 150)
        self.assertEqual(strategy.config.take_profit_ticks, 200)

    def test_discovery_resolves_exact_classes(self):
        descriptor = resolve_strategy(
            "ichimoku_cloud_quant_scalping_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, IchimokuCloudQuantScalpingConfig)
        self.assertIs(descriptor.strategy_cls, IchimokuCloudQuantScalping)

    def test_donchian_mid_uses_current_window(self):
        indicator = _DonchianMid(3)
        indicator.update(10.0, 8.0)
        indicator.update(12.0, 9.0)
        self.assertIsNone(indicator.value)
        indicator.update(11.0, 7.0)
        self.assertEqual(indicator.value, 9.5)

    def test_dmi_uses_pine_zero_initialized_recursion(self):
        indicator = _PineV2Dmi(14)
        indicator.update(100.0, 90.0, 95.0)
        self.assertEqual(indicator.plus_di, 100.0)
        self.assertEqual(indicator.minus_di, 0.0)
        self.assertIsNone(indicator.adx)

    def test_session_is_inclusive_at_start_and_exclusive_at_end(self):
        strategy = self.make_strategy()
        minute_ns = 60_000_000_000
        self.assertTrue(strategy._is_trading_session(4 * 60 * minute_ns))
        self.assertTrue(strategy._is_trading_session(14 * 60 * minute_ns + 59 * minute_ns))
        self.assertFalse(strategy._is_trading_session(15 * 60 * minute_ns))

    def test_disabled_session_matches_source_and_blocks_trading(self):
        strategy = self.make_strategy(use_trade_session=False)
        self.assertFalse(strategy._is_trading_session(10 * 60 * 60_000_000_000))

    def test_protective_prices_use_instrument_ticks_for_both_sides(self):
        strategy = self.make_strategy()
        strategy.instrument = SimpleNamespace(
            price_increment=SimpleNamespace(as_double=lambda: 0.1),
        )
        self.assertEqual(strategy._protective_prices(OrderSide.BUY, 100.0), (120.0, 85.0))
        self.assertEqual(strategy._protective_prices(OrderSide.SELL, 100.0), (80.0, 115.0))

    def test_invalid_session_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trade_session"):
            self.make_strategy(trade_session="2500-1500")


if __name__ == "__main__":
    unittest.main()


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ichimoku_cloud_quant_scalping_strategy import strategy as _module
from strategies.ichimoku_cloud_quant_scalping_strategy.strategy import IchimokuCloudQuantScalping as _Strategy
from strategies.ichimoku_cloud_quant_scalping_strategy.strategy import IchimokuCloudQuantScalpingConfig as _Config


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.ichimoku_cloud_quant_scalping_strategy.strategy as strategy_module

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

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ichimoku-cloud-quant-scalping-strategy"
_SIZER = "_qty"
_STOP_PCT = 1.5  # source stop: 150 ticks x 0.01 tick from a 100.0 average fill
_SHORTS = True
_MONDAY_NS = 1_754_870_400_000_000_000


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = _InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = _BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert "trade_size" not in strategy
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["shorting_supported"] is _SHORTS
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
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_ticks": 0},
        {"take_profit_ticks": 0},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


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
    quantity = _size(_sizing_strategy(leverage=leverage))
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
    assert calls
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        ts_event=_MONDAY_NS,
        open=_NS(as_double=lambda: close),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: 100.0),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(dict(allow_long=True, allow_short=True))
    cfg.update(_harness_cfg())
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", **kw),
            bracket=lambda **kw: _NS(kind="bracket", **kw),
            stop_market=lambda **kw: _NS(kind="stop_market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        submit_order_list=lambda order_list: calls.append(("submit", order_list)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


_REVERSAL = False


def _harness_cfg():
    return {"stop_loss_ticks": 150, "take_profit_ticks": 200, "use_trade_session": True}


def _harness_attrs():
    return {
        "_exit_pending": False,
        "_advance": lambda bar: None,
        "_is_trading_session": lambda ts: True,
        "_signals": lambda bar, conversion: (False, False),
        "instrument": _NS(
            make_price=lambda value: value,
            multiplier=1.0,
            price_increment=_NS(as_double=lambda: 0.01),
        ),
    }


def _long_signal():
    return {
        "_advance": lambda bar: 100.0,
        "_signals": lambda bar, conversion: (True, False),
        "_protect_orphan_position": lambda bar: False,
    }


def _short_signal():
    return {
        "_advance": lambda bar: 110.0,
        "_signals": lambda bar, conversion: (False, True),
        "_protect_orphan_position": lambda bar: False,
    }


_SIGNAL_BAR = dict(low=104.5, high=105.0, close=105.0)


def test_v3_bracket_entry_is_sized_and_carries_source_tick_levels():
    strategy, calls, _ = _harness(attrs=_long_signal())
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    (order_list,) = _submitted(calls)
    assert order_list.kind == "bracket" and order_list.quantity == 3.0
    assert order_list.tp_price == _pytest.approx(105.0 + 2.0)
    assert order_list.sl_trigger_price == _pytest.approx(105.0 - 1.5)


def test_v3_opposite_signal_cancels_and_closes_without_new_entry():
    strategy, calls, _ = _harness(long=True, avg=105.0, open_orders=[object()], attrs=_short_signal())
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_position_without_orders_rebuilds_reduce_only_stop():
    strategy, calls, _ = _harness(long=True, avg=100.0, qty=2.0)
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    (order,) = _submitted(calls)
    assert order.kind == "stop_market" and order.reduce_only is True
    assert order.order_side == _OrderSide.SELL and order.quantity == 2.0
    assert order.trigger_price == _pytest.approx(98.5)
    assert strategy._exit_pending is False
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    (order,) = _submitted(calls)
    assert order.order_side == _OrderSide.BUY and order.trigger_price == _pytest.approx(101.5)


def test_v3_working_bracket_children_are_not_rebuilt():
    strategy, calls, _ = _harness(long=True, avg=100.0, open_orders=[object()])
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def _on_bar(strategy, bar):
    strategy.on_bar(bar)


def _long_stop_bar(offset=0.0):
    edge = 100.0 - _STOP_PCT + offset
    return _v3_bar(low=edge, high=100.0, close=edge)


def _short_stop_bar(offset=0.0):
    edge = 100.0 + _STOP_PCT - offset
    return _v3_bar(low=100.0, high=edge, close=edge)


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar())
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    _on_bar(strategy, _v3_bar(low=100.0, high=100.0, close=100.0))  # still open: keep closing
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    state.orders = [object()]
    calls.clear()
    _on_bar(strategy, _v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_long_stop_near_miss_keeps_position():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    assert strategy._exit_pending is False


@_pytest.mark.skipif(not _SHORTS, reason="long-only source")
def test_v3_short_stop_closes_reduce_only_and_near_miss_does_not():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _on_bar(strategy, _short_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    _on_bar(strategy, _short_stop_bar())
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_without_strategy_state_is_still_protected():
    # A fresh instance (restart) holding a position has no entry/bracket state;
    # the loss exit must still be derived from the actual average fill.
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar())
    assert ("close", "TEST", True) in calls
    assert strategy._exit_pending is True


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_called_once_with(_SIGNAL_BAR["close"])
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert ("close", "TEST", True) not in calls


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=_SIGNAL_BAR["close"], attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_long_signal())
    strategy._exit_pending = True
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (_OrderSide.BUY, _SIGNAL_BAR["close"])
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(_SIGNAL_BAR["close"])
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_short_reversal_from_long_closes_first():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_short_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._pending_reversal == (_OrderSide.SELL, _SIGNAL_BAR["close"])


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_stale_reversal_is_dropped_next_bar_and_stop_drops_it():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert strategy._pending_reversal is not None
    strategy.on_stop()
    assert strategy._pending_reversal is None
