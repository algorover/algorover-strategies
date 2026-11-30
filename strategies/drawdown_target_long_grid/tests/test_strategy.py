import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.drawdown_target_long_grid import DrawdownTargetLongGrid, DrawdownTargetLongGridConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DrawdownTargetLongGridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DrawdownTargetLongGrid(config)
        self.assertEqual(strategy.config.profit_target_pct, 5.0)
        self.assertEqual(strategy.config.max_legs_per_cycle, 20)
        bad = DrawdownTargetLongGridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            order_fraction=0.2,
            max_total_exposure_fraction=1.0,
        )  # 20 legs x 0.2 exceeds the envelope
        with self.assertRaises(ValueError):
            DrawdownTargetLongGrid(bad)



# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.drawdown_target_long_grid import strategy as _module
from strategies.drawdown_target_long_grid.strategy import DrawdownTargetLongGrid as _Strategy
from strategies.drawdown_target_long_grid.strategy import DrawdownTargetLongGridConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "drawdown-target-long-grid"
_SIZER = "_quantity"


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
    config = _v3_config()
    _Strategy(config)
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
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
        {"stop_loss_pct": 100.0},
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


def _bar(*, open_=100.0, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), stop_loss_pct=10.0,
             attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", stop_loss_pct=stop_loss_pct)
    cfg.update(config)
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
            order=lambda client_order_id: None,
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_HARNESS_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


from nautilus_trader.model.enums import OrderSide as _OrderSide


def _HARNESS_ATTRS():
    return {"_initial_price": None, "_cycle_active": False, "_legs_this_cycle": 0,
            "_exit_pending": False}


_GRID = dict(profit_target_pct=9.0, rebuy_drop_pct=5.0, max_legs_per_cycle=20, stop_loss_pct=20.0)


def _grid_sizing_strategy():
    preset = _v3_preset()["strategy"]
    return _sizing_strategy(**{
        name: preset[name]
        for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
                     "max_total_exposure_fraction")
    })


def test_v3_static_leg_budget_invariant_holds_for_preset():
    preset = _v3_preset()["strategy"]
    assert preset["order_fraction"] * preset["max_legs_per_cycle"] <= preset["max_total_exposure_fraction"] + 1e-9
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(max_legs_per_cycle=21))


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    strategy = _grid_sizing_strategy()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction
    cfg = strategy.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = _v3_preset()["strategy"]["max_legs_per_cycle"]
    # Legs 1..19 filled (gross at mark); leg 20 fits exactly inside the envelope.
    quantity = _size(strategy, gross=leg * (legs - 1))
    assert float(quantity) == _pytest.approx(leg / (100.0 * 2.0), abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Leg 21 (all 20 filled): rejected by the current-equity exposure cap.
    assert _size(strategy, gross=leg * legs) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    # A reserved (unfilled) leg counts the same as a filled one.
    assert _size(strategy, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_strategy_leg_counter_stops_sizing_after_last_leg():
    strategy, calls, _ = _harness(long=True, avg=95.0, **_GRID,
                                  attrs={"_initial_price": 100.0, "_cycle_active": True,
                                         "_legs_this_cycle": 19})
    strategy.on_bar(_bar(low=94.0, high=96.0, close=95.0))
    strategy._quantity.assert_called_once_with(95.0)
    assert strategy._legs_this_cycle == 20
    assert _submitted(calls)[0].order_side == _OrderSide.BUY
    strategy.on_bar(_bar(low=93.0, high=95.0, close=94.0))
    strategy._quantity.assert_called_once()  # no 21st leg
    assert strategy._legs_this_cycle == 20


def test_v3_rebuy_only_below_threshold_and_one_leg_per_bar_without_pending():
    attrs = {"_initial_price": 100.0, "_cycle_active": True, "_legs_this_cycle": 3}
    strategy, calls, _ = _harness(long=True, avg=97.0, **_GRID, attrs=dict(attrs))
    strategy.on_bar(_bar(low=95.5, high=96.0, close=95.01))
    strategy._quantity.assert_not_called()
    strategy, calls, _ = _harness(long=True, avg=97.0, open_orders=[object()], **_GRID, attrs=dict(attrs))
    strategy.on_bar(_bar(low=90.0, high=96.0, close=94.0))
    strategy._quantity.assert_not_called()
    assert calls == []


def test_v3_flat_bar_anchors_cycle_and_sizes_first_leg():
    strategy, calls, _ = _harness(**_GRID)
    strategy.on_bar(_bar(close=105.0))
    strategy._quantity.assert_called_once_with(105.0)
    assert strategy._initial_price == 105.0 and strategy._cycle_active is True
    assert strategy._legs_this_cycle == 1


def test_v3_profit_exit_cancels_pending_and_latches_reduce_only_close():
    strategy, calls, state = _harness(long=True, avg=100.0, open_orders=[object()], **_GRID,
                                      attrs={"_initial_price": 100.0, "_cycle_active": True,
                                             "_legs_this_cycle": 4})
    strategy.on_bar(_bar(low=105.0, high=110.0, close=109.5))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy._cycle_active is False
    assert strategy._legs_this_cycle == 0
    strategy._quantity.assert_not_called()
    state.long, state.positions, state.orders = False, [], []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    calls.clear()
    strategy.on_bar(_bar(close=108.0))  # next flat bar starts a new cycle
    strategy._quantity.assert_called_once_with(108.0)


def test_v3_stop_from_average_fill_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, **_GRID,
                                      attrs={"_initial_price": 110.0, "_cycle_active": True,
                                             "_legs_this_cycle": 8})
    strategy.on_bar(_bar(low=80.01, high=85.0, close=82.0))
    assert ("close", "TEST", True) not in calls
    strategy._quantity.assert_called_once_with(82.0)  # near miss: grid keeps adding
    strategy._quantity.reset_mock()
    strategy.on_bar(_bar(low=80.0, high=85.0, close=82.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=90.0, high=95.0, close=92.0))  # still open: keep closing
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar(close=90.0))
    assert calls == [("cancel_all", "TEST")] and strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar(close=90.0))
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_v3_long_without_cycle_state_is_flattened_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=100.0, **_GRID)
    strategy.on_bar(_bar(low=99.0, high=101.0, close=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy._quantity.assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True, **_GRID)
    strategy.on_stop()
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]


if __name__ == "__main__":
    unittest.main()
