import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_trend_atr_grid_long import EmaTrendAtrGridLong, EmaTrendAtrGridLongConfig


def _bar(close: float, ts: int, *, open_: float | None = None, volume: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    o = open_ if open_ is not None else close - 5.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.1f}"),
        high=Price.from_str(f"{close + 10:.1f}"),
        low=Price.from_str(f"{close - 10:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str(f"{volume:.1f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaTrendAtrGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.order_fraction, 0.01)

    def test_indicator_path_warms(self) -> None:
        config = EmaTrendAtrGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=5,
        )
        strategy = EmaTrendAtrGridLong(config)
        for i in range(220):
            close = 50000.0 + math.sin(i / 2.5) * 80.0
            bar = _bar(close, i + 1, volume=1000.0 + i * 10)
            strategy._advance(bar, trade=False)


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

from strategies.ema_trend_atr_grid_long import strategy as _module
from strategies.ema_trend_atr_grid_long.strategy import EmaTrendAtrGridLong as _Strategy
from strategies.ema_trend_atr_grid_long.strategy import EmaTrendAtrGridLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ema-trend-atr-grid-long"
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
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ():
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: close if open_ is None else open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: 100.0),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    preset = dict(_v3_preset()["strategy"])
    preset.update(instrument_id="TEST", bar_type="signal")
    preset.update(config)
    strategy = _NS(
        config=_NS(**preset),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0,
                       price_increment=_NS(as_double=lambda: 0.01)),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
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


def _harness_attrs():
    return {"_exit_pending": False, "_legs": [], "_pending_legs": {}, "_pending_entries": [],
            "_grid_active": False, "_stop_price": 0.0, "_exit1_price": 0.0,
            "_event_baseline": None, "_event_submitted_notional": 0.0,
            "_advance": lambda *args, **kwargs: None}


def _grid_harness(*, fill=True, **kwargs):
    strategy, calls, state = _harness(**kwargs)
    counter = iter(range(1, 1000))
    orders = {}

    def market(**kw):
        order = _NS(kind="market", client_order_id=f"O-{next(counter)}", is_closed=False, **kw)
        orders[order.client_order_id] = order
        return order

    def submit(order):
        calls.append(("submit", order))
        if fill and not getattr(order, "reduce_only", False):
            order.is_closed = True
            strategy.on_order_filled(_NS(client_order_id=order.client_order_id, last_qty=order.quantity))

    strategy.order_factory = _NS(market=market)
    strategy.submit_order = submit
    strategy.cache.order = lambda oid: orders.get(oid)
    strategy.instrument.make_qty = lambda raw, round_down: _NS(as_double=lambda: raw, value=raw)
    return strategy, calls, state


def _armed_state(grid_size=10.0):
    return {"_advance": lambda *args, **kwargs: {"arm_grid": False, "grid_size": grid_size}}


def _arm(strategy, close=100.0, grid_size=10.0):
    strategy._arm_grid(close, grid_size)


def test_v3_static_leg_budget_fits_envelope():
    strategy = _v3_preset()["strategy"]
    legs = min(strategy["max_grid_legs"], 3)
    assert strategy["order_fraction"] * legs <= strategy["max_total_exposure_fraction"]
    assert strategy["order_fraction"] == _pytest.approx(1000.0 / strategy["initial_capital"])
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(order_fraction=0.02))
    _Strategy(_v3_config(order_fraction=0.02, max_grid_legs=1))


def _leg_sizer(**overrides):
    preset = _v3_preset()["strategy"]
    strategy = _sizing_strategy(order_fraction=preset["order_fraction"],
                                max_total_exposure_fraction=preset["max_total_exposure_fraction"],
                                max_equivalent_leverage=preset["max_total_exposure_fraction"], **overrides)
    strategy._event_baseline = None
    strategy._event_submitted_notional = 0.0
    return strategy


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    # Two legs already filled (gross 2000): the third fits 3600, a fourth does not.
    assert _size(_leg_sizer(), gross=2000.0) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(_leg_sizer(), gross=3000.0) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_same_bar_legs_are_reserved_exactly_once(capsys):
    strategy = _leg_sizer()
    assert _size(strategy) is not None  # first leg sets the event baseline
    capsys.readouterr()
    # Two legs submitted on this bar but not yet visible to the snapshot.
    strategy._event_submitted_notional = 2000.0
    assert _size(strategy) is not None
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == _pytest.approx(2000.0)
    strategy._event_submitted_notional = 3000.0
    assert _size(strategy) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # Once the snapshot already shows those legs, they are not counted again.
    strategy._event_submitted_notional = 2000.0
    assert _size(strategy, gross=2000.0) is not None
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == _pytest.approx(0.0)


def test_v3_one_bar_touching_all_levels_sizes_each_leg_and_commits_fills():
    strategy, calls, state = _grid_harness(attrs=_armed_state())
    _arm(strategy)
    strategy._qty = _Mock(return_value=3.0)
    strategy.on_bar(_v3_bar(low=65.0, high=100.0, close=80.0))
    assert strategy._qty.call_count == 3
    assert [order.order_side for order in _submitted(calls)] == [_OrderSide.BUY] * 3
    assert [leg.quantity for leg in strategy._legs] == [3.0, 3.0, 3.0]
    assert strategy._pending_legs == {} and strategy._pending_entries == []


def test_v3_source_leg_bound_limits_same_bar_legs():
    strategy, calls, _ = _grid_harness(attrs=_armed_state(), max_grid_legs=2)
    _arm(strategy)
    strategy._qty = _Mock(return_value=3.0)
    strategy.on_bar(_v3_bar(low=65.0, high=100.0, close=80.0))
    assert strategy._qty.call_count == 2 and len(_submitted(calls)) == 2


def test_v3_rejected_leg_is_not_committed():
    strategy, calls, _ = _grid_harness(fill=False, attrs=_armed_state())
    _arm(strategy)
    strategy._qty = _Mock(return_value=3.0)
    strategy.on_bar(_v3_bar(low=85.0, high=100.0, close=88.0))
    (order,) = _submitted(calls)
    assert strategy._legs == [] and order.client_order_id in strategy._pending_legs
    strategy.on_order_denied(_NS(client_order_id=order.client_order_id))
    assert strategy._pending_legs == {} and strategy._legs == []


def test_v3_pending_order_blocks_new_legs():
    strategy, calls, _ = _grid_harness(open_orders=[object()], attrs=_armed_state())
    _arm(strategy)
    strategy._qty = _Mock(return_value=3.0)
    strategy.on_bar(_v3_bar(low=65.0, high=100.0, close=80.0))
    strategy._qty.assert_not_called()
    assert _submitted(calls) == []


def test_v3_leg_take_profit_is_reduce_only_and_capped_by_position():
    strategy, calls, _ = _grid_harness(long=True, qty=2.0, attrs=_armed_state())
    _arm(strategy)
    strategy._pending_entries = []
    strategy._legs = [_module._GridLeg(90.0, 100.0, 3.0)]
    strategy.on_bar(_v3_bar(low=95.0, high=101.0, close=99.0))
    (order,) = _submitted(calls)
    assert order.reduce_only is True and order.order_side == _OrderSide.SELL
    assert order.quantity.as_double() == 2.0
    assert strategy._legs == []


def test_v3_shared_stop_latches_until_flat():
    strategy, calls, state = _grid_harness(long=True, qty=3.0, attrs=_armed_state())
    _arm(strategy)  # stop at 100 - 5 x 10 = 50
    strategy._legs = [_module._GridLeg(90.0, 100.0, 3.0)]
    strategy.on_bar(_v3_bar(low=49.0, high=60.0, close=50.01))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=49.0, high=60.0, close=50.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy._grid_active is False
    assert strategy._legs == [] and strategy._pending_entries == []
    calls.clear()
    strategy.on_bar(_v3_bar(low=60.0, high=60.0, close=60.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    assert _submitted(calls) == []


def test_v3_restart_position_without_legs_is_closed_reduce_only():
    strategy, calls, _ = _grid_harness(long=True, qty=3.0, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))  # indicators still warming up
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_unexpected_short_is_closed_reduce_only():
    strategy, calls, _ = _grid_harness(short=True, attrs=_armed_state())
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_latch_blocks_new_legs():
    strategy, calls, _ = _grid_harness(attrs=_armed_state())
    _arm(strategy)
    strategy._exit_pending = True
    strategy._qty = _Mock(return_value=3.0)
    strategy.on_bar(_v3_bar(low=65.0, high=100.0, close=80.0))
    strategy._qty.assert_not_called()
    assert _submitted(calls) == []


def test_v3_shutdown_cancels_and_closes_reduce_only():
    strategy, calls, _ = _grid_harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
