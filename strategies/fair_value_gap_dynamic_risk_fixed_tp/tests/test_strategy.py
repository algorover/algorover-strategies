from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.fair_value_gap_dynamic_risk_fixed_tp as package
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import FairValueGapDynamicRiskFixedTpConfig
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import detect_fvg_signals
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import select_entry_side
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import should_close_for_equity_loss
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import take_profit_price


class SignalTest(unittest.TestCase):
    def test_absolute_gap_rules_preserve_source_direction_labels(self) -> None:
        signals = detect_fvg_signals(
            low_two_bars_ago=100.0,
            high_two_bars_ago=110.0,
            previous_low=101.0,
            previous_high=109.0,
            current_close=105.0,
            threshold_percent=0.5,
        )
        self.assertEqual(signals, (True, True))

    def test_threshold_comparison_is_strict(self) -> None:
        signals = detect_fvg_signals(
            low_two_bars_ago=100.0,
            high_two_bars_ago=100.5,
            previous_low=100.0,
            previous_high=100.5,
            current_close=100.0,
            threshold_percent=0.5,
        )
        self.assertEqual(signals, (False, False))

    def test_later_short_entry_has_source_precedence(self) -> None:
        self.assertEqual(select_entry_side(True, True), OrderSide.SELL)
        self.assertEqual(select_entry_side(True, False), OrderSide.BUY)
        self.assertIsNone(select_entry_side(False, False))


class ExitTest(unittest.TestCase):
    def test_take_profit_uses_source_500_tick_distance(self) -> None:
        self.assertEqual(
            take_profit_price(
                average_entry_price=100.0,
                price_increment=0.01,
                take_profit_pips=50,
                pip_multiplier=10,
                is_long=True,
            ),
            105.0,
        )
        self.assertEqual(
            take_profit_price(
                average_entry_price=100.0,
                price_increment=0.01,
                take_profit_pips=50,
                pip_multiplier=10,
                is_long=False,
            ),
            95.0,
        )

    def test_equity_loss_uses_current_equity_and_strict_comparison(self) -> None:
        self.assertFalse(
            should_close_for_equity_loss(
                open_profit=-5.0,
                realized_equity=505.0,
                stop_loss_percent=1.0,
            ),
        )
        self.assertTrue(
            should_close_for_equity_loss(
                open_profit=-5.01,
                realized_equity=505.0,
                stop_loss_percent=1.0,
            ),
        )


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_numeric_defaults(self) -> None:
        config = FairValueGapDynamicRiskFixedTpConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(config.fvg_threshold_percent, 0.5)
        self.assertEqual(config.take_profit_pips, 50)
        self.assertEqual(config.pip_multiplier, 10)
        self.assertEqual(config.stop_loss_percent, 1.0)
        self.assertEqual(config.initial_capital, 500.0)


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

from strategies.fair_value_gap_dynamic_risk_fixed_tp import strategy as _module
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import FairValueGapDynamicRiskFixedTp as _Strategy
from strategies.fair_value_gap_dynamic_risk_fixed_tp.strategy import FairValueGapDynamicRiskFixedTpConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fair-value-gap-dynamic-risk-fixed-tp"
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
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["benchmark_directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
            assert venue["starting_balance"] == strategy["initial_capital"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_percent": 0.05}, {"stop_loss_percent": 100.0}])
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


# ------------------------------------------------------------ order-path harness


def _hbar(*, open_=100.0, low=100.0, high=110.0, close=105.0, ts=0):
    return _NS(
        bar_type="signal",
        ts_event=ts,
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    cfg["bar_type"] = "signal"
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(multiplier=1.0),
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
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_BASE_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]



def _BASE_ATTRS():
    return {"pending_reversal": None, "_exit_pending": False, "_take_profit_armed": False,
            "bars": [], "_entry_side": lambda: None, "_equity_stop_triggered": lambda position, bar: False,
            "_open_position": None}


def _fvg(strategy, state, *, side=None, stop=False):
    strategy._entry_side = lambda: side
    strategy._equity_stop_triggered = lambda position, bar: stop
    strategy._open_position = lambda: state.positions[0] if state.positions else None
    strategy.bars = []
    tp = []
    strategy._submit_take_profit = lambda position: (tp.append(position), setattr(strategy, "_take_profit_armed", True))
    return tp


def _ev():
    return _NS(instrument_id="TEST")


def test_v3_flat_signal_sizes_one_opening_from_last_close():
    strategy, calls, state = _harness()
    _fvg(strategy, state, side=_OrderSide.SELL)
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL


def test_v3_pending_order_blocks_opening():
    strategy, calls, state = _harness(open_orders=[object()])
    _fvg(strategy, state, side=_OrderSide.BUY)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_equity_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True)
    strategy._take_profit_armed = True
    _fvg(strategy, state, side=_OrderSide.BUY, stop=True)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy._equity_stop_triggered = lambda position, bar: False
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(_ev())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_equity_stop_uses_runtime_equity_not_balance():
    strategy, _, _ = _harness(long=True)
    strategy.instrument = _NS(make_price=lambda value: value)
    strategy.config.instrument_id = _NS(venue="BINANCE")
    position = _NS(unrealized_pnl=lambda price: _NS(as_double=lambda: -5.01))
    with _patch.object(_module, "account_equity", return_value=500.0 - 5.01) as reader:
        assert _Strategy._equity_stop_triggered(strategy, position, _hbar(close=95.0)) is True
    reader.assert_called_once_with(strategy.portfolio, venue="BINANCE")
    position = _NS(unrealized_pnl=lambda price: _NS(as_double=lambda: -4.9))
    with _patch.object(_module, "account_equity", return_value=500.0 - 4.9):
        assert _Strategy._equity_stop_triggered(strategy, position, _hbar(close=95.0)) is False
    with _patch.object(_module, "account_equity", side_effect=ValueError("unavailable")):
        position = _NS(unrealized_pnl=lambda price: _NS(as_double=lambda: -5.01))
        assert _Strategy._equity_stop_triggered(strategy, position, _hbar(close=95.0)) is True


def test_v3_restart_position_without_target_rebuilds_it_once():
    strategy, calls, state = _harness(short=True, avg=100.0)
    tp = _fvg(strategy, state)
    strategy.on_bar(_hbar())
    assert len(tp) == 1 and tp[0] is state.positions[0]
    strategy.on_bar(_hbar())
    assert len(tp) == 1
    assert calls == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy._take_profit_armed = True
    _fvg(strategy, state, side=_OrderSide.SELL)
    strategy.on_bar(_hbar(close=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.long, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(_ev())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL
    assert strategy.pending_reversal is None


def test_v3_latch_blocks_entry_signal():
    strategy, calls, state = _harness()
    _fvg(strategy, state, side=_OrderSide.SELL)
    strategy._exit_pending = True
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_drops_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.pending_reversal = _OrderSide.SELL
    strategy.on_stop()
    assert strategy.pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_fixed_quantity_mapping_meets_venue_minimum():
    cfg = _v3_preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional == _pytest.approx(75.13, abs=0.01)
    assert notional >= 5.0  # Binance USDT-M SOLUSDT minimum notional
