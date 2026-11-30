from __future__ import annotations

import unittest

from strategies.ema_macd_momentum_tracking_strategy.strategy import _PineAtr
from strategies.ema_macd_momentum_tracking_strategy.strategy import atr_exit_trigger
from strategies.ema_macd_momentum_tracking_strategy.strategy import crossover_direction


class CrossoverDirectionTest(unittest.TestCase):
    def test_returns_long_only_for_two_simultaneous_upward_crosses(self) -> None:
        result = crossover_direction(
            previous_fast_ema=99.0,
            previous_slow_ema=100.0,
            fast_ema=101.0,
            slow_ema=100.0,
            previous_macd_line=-1.0,
            previous_signal_line=-0.5,
            macd_line=0.5,
            signal_line=0.25,
        )
        self.assertEqual(result, "LONG")

    def test_returns_short_only_for_two_simultaneous_downward_crosses(self) -> None:
        result = crossover_direction(
            previous_fast_ema=101.0,
            previous_slow_ema=100.0,
            fast_ema=99.0,
            slow_ema=100.0,
            previous_macd_line=1.0,
            previous_signal_line=0.5,
            macd_line=-0.5,
            signal_line=-0.25,
        )
        self.assertEqual(result, "SHORT")

    def test_rejects_crosses_on_different_bars(self) -> None:
        result = crossover_direction(
            previous_fast_ema=99.0,
            previous_slow_ema=100.0,
            fast_ema=101.0,
            slow_ema=100.0,
            previous_macd_line=0.5,
            previous_signal_line=0.25,
            macd_line=0.75,
            signal_line=0.5,
        )
        self.assertIsNone(result)


class AtrExitTriggerTest(unittest.TestCase):
    def test_uses_one_atr_stop_and_two_atr_take_profit(self) -> None:
        self.assertEqual(
            atr_exit_trigger(
                side="LONG",
                open_price=100.0,
                high_price=107.0,
                low_price=99.0,
                average_price=100.0,
                atr=2.0,
                multiplier=1.5,
            ),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            atr_exit_trigger(
                side="SHORT",
                open_price=100.0,
                high_price=104.0,
                low_price=99.0,
                average_price=100.0,
                atr=2.0,
                multiplier=1.5,
            ),
            "STOP_LOSS",
        )

    def test_resolves_a_two_sided_bar_by_the_source_bar_path(self) -> None:
        result = atr_exit_trigger(
            side="LONG",
            open_price=104.0,
            high_price=107.0,
            low_price=96.0,
            average_price=100.0,
            atr=2.0,
            multiplier=1.5,
        )
        self.assertEqual(result, "TAKE_PROFIT")


class PineAtrTest(unittest.TestCase):
    def test_seeds_with_sma_then_uses_wilder_smoothing(self) -> None:
        atr = _PineAtr(3)
        atr.update(11.0, 9.0, 10.0)
        atr.update(13.0, 10.0, 12.0)
        atr.update(14.0, 11.0, 13.0)
        self.assertTrue(atr.initialized)
        self.assertAlmostEqual(atr.value, 8.0 / 3.0)

        atr.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(atr.value, 22.0 / 9.0)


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

from strategies.ema_macd_momentum_tracking_strategy import strategy as _module
from strategies.ema_macd_momentum_tracking_strategy.strategy import EmaMacdMomentumTracking as _Strategy
from strategies.ema_macd_momentum_tracking_strategy.strategy import EmaMacdMomentumTrackingConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ema-macd-momentum-tracking-strategy"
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
        {"fast_ema_period": 21},
        {"order_fraction": 0.8},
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
        open=_NS(as_double=lambda: close),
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
    cfg.update(dict(atr_multiplier=1.5))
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
    return {"_pending_reversal": None, "_exit_pending": False, "_entry_grace": False, "_last_position_side": None, "atr": _NS(initialized=True, value=2.0), "_update_state": lambda bar: None, "_ready": lambda: True, "_signal_direction": lambda: None}


def _long_signal():
    return {"_signal_direction": lambda: "LONG"}


def _short_signal():
    return {"_signal_direction": lambda: "SHORT"}


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (_OrderSide.BUY, 105.0)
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
    assert strategy._pending_reversal is None


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_long_signal())
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls



def test_v3_atr_stop_from_average_fill_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy._last_position_side = "LONG"
    strategy.on_bar(_v3_bar(low=97.01, high=100.0, close=100.0))  # stop = 100 - 1.5 x 2
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=97.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_atr_stop_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy._last_position_side = "SHORT"
    strategy.on_bar(_v3_bar(low=100.0, high=103.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_first_bar_after_own_entry_keeps_source_grace():
    strategy, calls, state = _harness(attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    state.long = True
    state.positions = [_NS(quantity=3.0, is_long=True, is_short=False, avg_px_open=105.0)]
    strategy._signal_direction = lambda: None
    strategy.on_bar(_v3_bar(low=90.0, high=105.0, close=100.0))  # grace bar: no exit
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=90.0, high=105.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_checks_atr_stop_immediately():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=96.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_without_atr_history_fails_closed():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.atr = _NS(initialized=False, value=0.0)
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()
