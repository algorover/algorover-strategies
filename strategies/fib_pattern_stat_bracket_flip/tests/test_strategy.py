import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_pattern_stat_bracket_flip import (
    FibPatternStatBracketFlip,
    FibPatternStatBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 30:.2f}"),
        low=Price.from_str(f"{close - 30:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = FibPatternStatBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fib_lookback=10,
            lookback_window=15,
            stat_period=10,
            pattern_length=3,
        )
        self.strategy = FibPatternStatBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.fib_level_low, 0.19)

    def test_advance_numeric_path(self) -> None:
        close = 40000.0
        for index in range(20):
            close += 25.0 * (1 if index % 2 == 0 else -1)
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index < 9:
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

from strategies.fib_pattern_stat_bracket_flip import strategy as _module
from strategies.fib_pattern_stat_bracket_flip.strategy import FibPatternStatBracketFlip as _Strategy
from strategies.fib_pattern_stat_bracket_flip.strategy import FibPatternStatBracketFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fib-pattern-stat-bracket-flip"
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
    for legacy in ("notional_fraction", "quantity", "trade_size"):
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
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.001},
        {"tp_close_fraction": 1.5},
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None, bar_type="signal"):
    return _NS(
        bar_type=bar_type,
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
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(dict(stop_loss_pct=1.0, use_atr_for_sl=True, atr_multiplier=2.0, use_trailing_stop=True, trailing_stop_pct=1.5, tp_step_pct=0.5, tp_levels=7, tp_close_fraction=0.1428))
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0, price_increment=0.01,
                       make_qty=lambda raw, round_down: _NS(as_double=lambda: int(raw * 100) / 100)),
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

_Q = _NS(as_double=lambda: 3.0)


def _harness_attrs():
    return {
        "_pending_reversal": None,
        "_exit_pending": False,
        "_entry_price": 0.0,
        "_entry_qty": 0.0,
        "_stop_price": 0.0,
        "_tp_hits": 0,
        "_is_long": False,
        "_atr": _NS(value=None),
        "_advance": lambda *args, **kwargs: (False, False),
    }


def _h(**kwargs):
    strategy, calls, state = _harness(**kwargs)
    setattr(strategy, _SIZER, _Mock(return_value=_Q))
    return strategy, calls, state


def _long_signal():
    return {"_advance": lambda *args, **kwargs: (True, False)}


def _short_signal():
    return {"_advance": lambda *args, **kwargs: (False, True)}


def test_v3_flat_signal_sizes_one_opening_and_arms_stop():
    strategy, calls, _ = _h(attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._stop_price == _pytest.approx(99.0) and strategy._entry_qty == 3.0


def test_v3_rejected_sizing_arms_nothing():
    strategy, calls, _ = _h(attrs=_short_signal())
    setattr(strategy, _SIZER, _Mock(return_value=None))
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert _submitted(calls) == [] and strategy._entry_price == 0.0


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _h(open_orders=[object()], attrs=_short_signal())
    strategy.on_bar(_v3_bar(close=100.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _h(short=True, avg=100.0, use_trailing_stop=False, attrs=_long_signal())
    strategy._entry_price, strategy._stop_price = 100.0, 110.0
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (_OrderSide.BUY, 100.0)
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None and strategy._stop_price == _pytest.approx(99.0)


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _h(attrs=_long_signal())
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(close=100.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _h(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _h(long=True, avg=100.0, use_trailing_stop=False, attrs=_long_signal())
    strategy._entry_price, strategy._stop_price, strategy._is_long = 100.0, 99.0, True
    strategy.on_bar(_v3_bar(low=99.01, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=99.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy._entry_price == 0.0
    calls.clear()
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_take_profit_step_is_reduce_only_partial_close():
    strategy, calls, _ = _h(short=True, avg=100.0, use_trailing_stop=False)
    strategy._entry_price, strategy._stop_price, strategy._entry_qty = 100.0, 101.0, 3.0
    strategy.on_bar(_v3_bar(low=99.5, high=100.0, close=99.8))
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].reduce_only is True
    assert submitted[0].order_side == _OrderSide.BUY
    assert submitted[0].quantity.as_double() == _pytest.approx(0.42)
    assert strategy._tp_hits == 1 and strategy._exit_pending is False


def test_v3_final_take_profit_latches_close():
    strategy, calls, _ = _h(long=True, avg=100.0, use_trailing_stop=False, tp_levels=1)
    strategy._entry_price, strategy._stop_price, strategy._entry_qty = 100.0, 99.0, 3.0
    strategy.on_bar(_v3_bar(low=100.0, high=100.5, close=100.4))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_without_bracket_rebuilds_stop_from_average_fill():
    strategy, calls, _ = _h(long=True, qty=2.0, avg=100.0, use_trailing_stop=False)
    strategy.on_bar(_v3_bar(low=99.5, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    assert strategy._stop_price == _pytest.approx(99.0) and strategy._entry_qty == 2.0
    strategy.on_bar(_v3_bar(low=99.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_without_derivable_stop_fails_closed():
    strategy, calls, _ = _h(short=True, avg=0.0)
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
