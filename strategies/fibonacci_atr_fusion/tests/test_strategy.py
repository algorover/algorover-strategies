from __future__ import annotations

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fibonacci_atr_fusion import __all__
from strategies.fibonacci_atr_fusion.strategy import FibonacciPressure
from strategies.fibonacci_atr_fusion.strategy import crossed_above
from strategies.fibonacci_atr_fusion.strategy import crossed_below
from strategies.fibonacci_atr_fusion.strategy import desired_side


class FibonacciPressureTest(unittest.TestCase):
    def test_pressure_matches_direct_source_formula_after_warmup(self) -> None:
        indicator = FibonacciPressure(smoothing_period=3)
        values: list[float] = []
        for index in range(59):
            previous, current = indicator.update(
                high=101.0 + index,
                low=99.0 + index,
                close=100.0 + index,
            )
            if current is not None:
                values.append(current)
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[-1], 50.0)
        self.assertAlmostEqual(previous or 0.0, 50.0)

    def test_flat_true_range_defers_value_instead_of_dividing_by_zero(self) -> None:
        indicator = FibonacciPressure(smoothing_period=3)
        for _ in range(60):
            indicator.update(high=100.0, low=100.0, close=100.0)
        self.assertIsNone(indicator.value)


class SourceSignalTest(unittest.TestCase):
    def test_cross_helpers_match_pine_boundary_semantics(self) -> None:
        self.assertTrue(crossed_above(58.0, 58.1, 58.0))
        self.assertFalse(crossed_above(58.1, 58.2, 58.0))
        self.assertTrue(crossed_below(42.0, 41.9, 42.0))
        self.assertFalse(crossed_below(41.9, 41.8, 42.0))

    def test_both_direction_reverses_on_source_entry_crosses(self) -> None:
        common = {
            "trading_direction": "Both",
            "long_entry_threshold": 58.0,
            "short_entry_threshold": 42.0,
            "long_exit_threshold": 42.0,
            "short_exit_threshold": 58.0,
        }
        self.assertEqual(
            desired_side(previous=57.0, current=59.0, current_side=-1, **common),
            1,
        )
        self.assertEqual(
            desired_side(previous=43.0, current=41.0, current_side=1, **common),
            -1,
        )

    def test_single_direction_uses_the_source_exit_cross(self) -> None:
        self.assertEqual(
            desired_side(
                previous=43.0,
                current=41.0,
                current_side=1,
                trading_direction="Long",
                long_entry_threshold=58.0,
                short_entry_threshold=42.0,
                long_exit_threshold=42.0,
                short_exit_threshold=58.0,
            ),
            0,
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["FibonacciAtrFusionConfig", "FibonacciAtrFusionStrategy"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "fibonacci_atr_fusion",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "FibonacciAtrFusionStrategy")
        self.assertEqual(resolved.config_cls.__name__, "FibonacciAtrFusionConfig")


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

from strategies.fibonacci_atr_fusion import strategy as _module
from strategies.fibonacci_atr_fusion.strategy import FibonacciAtrFusionStrategy as _Strategy
from strategies.fibonacci_atr_fusion.strategy import FibonacciAtrFusionConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fibonacci-atr-fusion"
_SIZER = "_qty"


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
    for legacy in ("notional_fraction", "quantity", "order_quantity", "trade_size", "order_size_percent"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert strategy["leverage"] * strategy["order_fraction"] == _pytest.approx(0.1)
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.05},
        {"tp1_percent": 120.0},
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None, volume=100.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: close if open_ is None else open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: volume),
        ts_event=0,
        ts_init=0,
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None,
             record=True, **config):
    calls = []
    positions = []
    if (long or short) and record:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(dict(stop_loss_pct=10.0, trading_direction='Both', long_entry_threshold=56.0, short_entry_threshold=44.0, long_exit_threshold=44.0, short_exit_threshold=56.0, trade_start_ns=0, use_take_profit=False))
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        clock=_NS(utc_now=lambda: None, timestamp_ns=lambda: 0),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
        elif isinstance(value, staticmethod):
            setattr(strategy, name, value.__func__)
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


def _pressure(previous, current):
    return _NS(update=lambda high, low, close: (previous, current))


def _harness_attrs():
    return {
        "_exit_pending": False, "_pending_open": None, "_pending_entry_order_id": None,
        "_pending_target": 0, "_pending_atr": None,
        "atr": _NS(update=lambda high, low, close: 5.0),
        "pressure": _pressure(50.0, 50.0),
        "order_factory": _NS(market=lambda **kw: _NS(kind="market", client_order_id="O-1", **kw)),
    }


_LONG = {"pressure": _pressure(55.0, 57.0)}
_SHORT = {"pressure": _pressure(45.0, 43.0)}


def test_v3_flat_cross_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_LONG)
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._pending_entry_order_id == "O-1" and strategy._pending_atr == 5.0


def test_v3_working_order_defers_opening_until_canceled():
    strategy, calls, state = _harness(open_orders=[object()], attrs=_SHORT)
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert calls[0] == ("cancel_all", "TEST")
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_LONG)
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_open is None


def test_v3_signal_exit_closes_reduce_only_without_sizing():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs={"pressure": _pressure(45.0, 43.0)},
                                  trading_direction="Long")
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=_LONG)
    strategy.on_bar(_v3_bar(low=90.01, high=100.0, close=95.0))
    assert ("close", "TEST", True) not in calls
    strategy.pressure = _pressure(55.0, 57.0)
    strategy.on_bar(_v3_bar(low=90.0, high=100.0, close=95.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    _flatten(state)
    state.orders = [object()]
    strategy.on_bar(_v3_bar(low=95.0, high=100.0, close=96.0))
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_stop_uses_actual_average_entry():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=95.0, high=109.99, close=100.0))
    assert calls == []
    strategy.on_bar(_v3_bar(low=95.0, high=110.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_without_position_record_closes_via_latch():
    strategy, calls, _ = _harness(long=True, record=False, attrs=_LONG)
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_take_profit_limits_are_reduce_only_partials_of_actual_position():
    strategy, calls, _ = _harness(long=True, qty=10.0, avg=100.0, use_take_profit=True,
                                  tp1_atr=1.0, tp2_atr=2.0, tp3_atr=3.0,
                                  tp1_percent=10.0, tp2_percent=20.0, tp3_percent=30.0)
    strategy.cache.positions_open = lambda **kw: [_NS(quantity=_NS(as_double=lambda: 10.0), avg_px_open=100.0)]
    strategy.instrument = _NS(make_qty=lambda raw, round_down: raw, make_price=lambda value: value)
    strategy.order_factory = _NS(limit=lambda **kw: _NS(kind="limit", **kw))
    strategy._pending_entry_order_id = "O-1"
    strategy._pending_target = 1
    strategy._pending_atr = 5.0
    strategy.on_order_filled(_NS(client_order_id="O-1", last_px=_NS(as_double=lambda: 100.0)))
    limits = _submitted(calls)
    assert [o.quantity for o in limits] == [1.0, 2.0, 3.0]
    assert [o.price for o in limits] == [105.0, 110.0, 115.0]
    assert all(o.reduce_only and o.order_side == _OrderSide.SELL for o in limits)
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_shutdown_drops_pending_open_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_open = (-1, 100.0, 5.0)
    strategy.on_stop()
    assert strategy._pending_open is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
