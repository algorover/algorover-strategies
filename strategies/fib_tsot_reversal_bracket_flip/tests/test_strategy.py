import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_tsot_reversal_bracket_flip import (
    FibTsotReversalBracketFlip,
    FibTsotReversalBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 100:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = FibTsotReversalBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            sensitivity=5.0,
        )
        self.strategy = FibTsotReversalBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward_ratio, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(160):
            close += 80.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index < 49:
                self.assertIsNone(result)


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

from strategies.fib_tsot_reversal_bracket_flip import strategy as _module
from strategies.fib_tsot_reversal_bracket_flip.strategy import FibTsotReversalBracketFlip as _Strategy
from strategies.fib_tsot_reversal_bracket_flip.strategy import FibTsotReversalBracketFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fib-tsot-reversal-bracket-flip"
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
    for name in ('atr_multiplier',):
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
    assert strategy["leverage"] * strategy["order_fraction"] == _pytest.approx(0.3)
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
        {"break_even_pct": 100.0},
        {"atr_multiplier": 0.05},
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
    cfg.update(dict(atr_multiplier=3.5, risk_reward_ratio=2.0, use_partial_tp=True, allow_reverse=True, break_even_pct=0.2))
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


def _state(can_long=False, can_short=False):
    return {"_advance": lambda *args, **kwargs: (can_long, can_short)}


def _harness_attrs():
    return {
        "_pending_reversal": None, "_exit_pending": False, "_atr_rma": _NS(value=2.0),
        "_in_long": False, "_in_short": False, "_first_tp_hit": False, "_entry_price": 0.0,
        "_entry_qty": 0.0, "_sl_price": 0.0, "_tp1": 0.0, "_tp2": 0.0, "_break_even": 0.0,
        **_state(),
    }


def test_v3_flat_signal_sizes_one_opening_with_atr_brackets():
    strategy, calls, _ = _harness(attrs=_state(can_long=True))
    strategy.on_bar(_v3_bar(low=100.0, high=106.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._sl_price == _pytest.approx(100.0 - 7.0)
    assert strategy._tp2 == _pytest.approx(105.0 + 2.0 * 12.0)


def test_v3_rejected_sizing_leaves_no_bracket_state():
    strategy, calls, _ = _harness(attrs=_state(can_short=True))
    setattr(strategy, _SIZER, _Mock(return_value=None))
    strategy.on_bar(_v3_bar(low=100.0, high=106.0, close=105.0))
    assert _submitted(calls) == [] and strategy._entry_price == 0.0 and not strategy._in_short


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_state(can_long=True))
    strategy.on_bar(_v3_bar(low=100.0, high=106.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_state(can_long=True))
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (1, 105.0, 104.0, 106.0)
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY and strategy._in_long


def test_v3_partial_take_profit_reduces_actual_position_reduce_only():
    strategy, calls, _ = _harness(long=True, qty=4.0, avg=100.0)
    strategy.instrument = _NS(make_qty=lambda raw, round_down: raw, multiplier=1.0)
    strategy._set_brackets(100.0, 98.0, 101.0, 2.0, long=True)  # sl 91, tp1 109, tp2 118
    strategy.on_bar(_v3_bar(low=100.0, high=109.0, close=108.0))
    (order,) = _submitted(calls)
    assert order.reduce_only and order.quantity == 2.0 and order.order_side == _OrderSide.SELL
    assert strategy._first_tp_hit and strategy._sl_price == strategy._break_even
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_atr_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=_state(can_long=True))
    strategy._set_brackets(100.0, 98.0, 101.0, 2.0, long=True)  # sl 91
    strategy.on_bar(_v3_bar(low=91.01, high=100.0, close=95.0))
    assert calls == []
    strategy.on_bar(_v3_bar(low=91.0, high=100.0, close=95.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy._entry_price == 0.0
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_applies_without_partial_take_profit():
    strategy, calls, _ = _harness(short=True, avg=100.0, use_partial_tp=False)
    strategy._set_brackets(100.0, 99.0, 102.0, 2.0, long=False)  # sl 109
    strategy.on_bar(_v3_bar(low=80.0, high=108.9, close=100.0))
    assert calls == []
    strategy.on_bar(_v3_bar(low=99.0, high=109.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_rebuilds_brackets_from_average_fill():
    strategy, calls, _ = _harness(long=True, avg=200.0)
    strategy.on_bar(_v3_bar(low=199.0, high=201.0, close=200.0))
    assert calls == [] and strategy._in_long
    assert strategy._sl_price == _pytest.approx(200.0 - 7.0)
    strategy.on_bar(_v3_bar(low=193.0, high=201.0, close=195.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_without_fill_or_atr_closes_via_latch():
    strategy, calls, _ = _harness(long=True, record=False, attrs=_state(can_long=True))
    strategy.on_bar(_v3_bar(low=104.0, high=106.0, close=105.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy2, calls2, _ = _harness(short=True, avg=100.0, attrs={"_atr_rma": _NS(value=None)})
    strategy2.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    assert calls2[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending and strategy2._exit_pending
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_shutdown_drops_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (-1, 100.0, 99.0, 101.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
