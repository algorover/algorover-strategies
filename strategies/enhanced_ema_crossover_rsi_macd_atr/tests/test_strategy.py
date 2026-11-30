from __future__ import annotations

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.enhanced_ema_crossover_rsi_macd_atr import EnhancedEmaCrossoverRsiMacdAtr
from strategies.enhanced_ema_crossover_rsi_macd_atr import EnhancedEmaCrossoverRsiMacdAtrConfig
from strategies.enhanced_ema_crossover_rsi_macd_atr.strategy import entry_direction
from strategies.enhanced_ema_crossover_rsi_macd_atr.strategy import exit_levels



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalTests(unittest.TestCase):
    def test_long_requires_every_strict_source_filter(self) -> None:
        values = {
            "previous_fast_ema": 9.0,
            "previous_slow_ema": 10.0,
            "fast_ema": 11.0,
            "slow_ema": 10.0,
            "rsi": 69.0,
            "macd_line": 2.0,
            "signal_line": 1.0,
            "atr": 11.01,
            "previous_atr": 10.0,
            "rsi_upper": 70.0,
            "rsi_lower": 30.0,
            "atr_growth_factor": 1.1,
        }
        self.assertEqual(entry_direction(**values), OrderSide.BUY)
        self.assertIsNone(entry_direction(**{**values, "rsi": 70.0}))
        self.assertIsNone(entry_direction(**{**values, "macd_line": 1.0}))
        self.assertIsNone(entry_direction(**{**values, "atr": 11.0}))

    def test_short_preserves_opposite_source_direction(self) -> None:
        side = entry_direction(
            previous_fast_ema=11.0,
            previous_slow_ema=10.0,
            fast_ema=9.0,
            slow_ema=10.0,
            rsi=31.0,
            macd_line=-2.0,
            signal_line=-1.0,
            atr=12.0,
            previous_atr=10.0,
            rsi_upper=70.0,
            rsi_lower=30.0,
            atr_growth_factor=1.1,
        )
        self.assertEqual(side, OrderSide.SELL)

    def test_exit_levels_use_fixed_points_from_signal_close(self) -> None:
        self.assertEqual(
            exit_levels(
                side=OrderSide.BUY,
                close=1000.0,
                stop_loss_points=100.0,
                take_profit_points=200.0,
            ),
            (900.0, 1200.0),
        )
        self.assertEqual(
            exit_levels(
                side=OrderSide.SELL,
                close=1000.0,
                stop_loss_points=100.0,
                take_profit_points=200.0,
            ),
            (1100.0, 800.0),
        )


class PackageTests(unittest.TestCase):
    def make_config(self) -> EnhancedEmaCrossoverRsiMacdAtrConfig:
        """Return a config using the exact source defaults and one-hour bars."""
        return EnhancedEmaCrossoverRsiMacdAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )

    def test_fmz_defaults_are_represented(self) -> None:
        config = self.make_config()
        self.assertEqual(config.fast_ema_period, 8)
        self.assertEqual(config.slow_ema_period, 14)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_upper, 70.0)
        self.assertEqual(config.rsi_lower, 30.0)
        self.assertEqual(config.macd_fast_period, 12)
        self.assertEqual(config.macd_slow_period, 26)
        self.assertEqual(config.macd_signal_period, 9)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_growth_factor, 1.1)
        self.assertEqual(config.stop_loss_points, 100.0)
        self.assertEqual(config.take_profit_points, 200.0)

    def test_package_discovery_exposes_exactly_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy("enhanced_ema_crossover_rsi_macd_atr")
        self.assertIs(descriptor.strategy_cls, EnhancedEmaCrossoverRsiMacdAtr)
        self.assertIs(descriptor.config_cls, EnhancedEmaCrossoverRsiMacdAtrConfig)

    def test_strategy_constructs_with_compiled_indicators(self) -> None:
        strategy = EnhancedEmaCrossoverRsiMacdAtr(self.make_config())
        self.assertEqual(strategy.fast_ema.period, 8)
        self.assertEqual(strategy.slow_ema.period, 14)
        self.assertEqual(strategy.rsi.period, 14)
        self.assertEqual(strategy.macd_fast_ema.period, 12)
        self.assertEqual(strategy.macd_slow_ema.period, 26)
        self.assertEqual(strategy.macd_signal_ema.period, 9)
        self.assertEqual(strategy.atr.period, 14)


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

from strategies.enhanced_ema_crossover_rsi_macd_atr import strategy as _module
from strategies.enhanced_ema_crossover_rsi_macd_atr.strategy import EnhancedEmaCrossoverRsiMacdAtr as _Strategy
from strategies.enhanced_ema_crossover_rsi_macd_atr.strategy import EnhancedEmaCrossoverRsiMacdAtrConfig as _Config


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.enhanced_ema_crossover_rsi_macd_atr.strategy as strategy_module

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
_SLUG = "enhanced-ema-crossover-rsi-macd-atr"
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
    for legacy in ("notional_fraction", "quantity", "order_quantity", "trade_size"):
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
    assert profile["benchmark_directionality"] == "long_only"
    assert manifest["taxonomy"]["directionality"] == "long_only"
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
    for item in manifest["limitations"] + manifest["capabilities"]:
        assert len(item) <= 256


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


def test_v3_preset_sizing_uses_budget_and_multiplier(capsys):
    preset = _v3_preset()["strategy"]
    strategy = _sizing_strategy(**{k: preset[k] for k in (
        "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
        "max_total_exposure_fraction")})
    quantity = _size(strategy)
    expected = preset["initial_capital"] * preset["leverage"] * preset["order_fraction"] / 200.0
    assert float(quantity) == _pytest.approx(expected, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"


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


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_points": 0.001},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


# ------------------------------------------------------------ order-path harness


def _harness(*, long=False, short=False, open_orders=(), inflight=()):
    calls = []
    state = _NS(long=long, short=short, orders=list(open_orders), inflight=list(inflight))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value),
        log=_NS(warning=lambda message: None),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: list(state.inflight),
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: [object()] if (state.long or state.short) else [],
        ),
        order_factory=_NS(bracket=lambda **kw: _NS(kind="bracket", **kw)),
        submit_order_list=lambda order_list: calls.append(("submit", order_list)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    strategy._exit_pending = False
    strategy._deferred_entry = None
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def test_v3_flat_signal_sizes_one_bracket_with_point_exits():
    strategy, calls, _ = _harness()
    strategy._on_signal(_OrderSide.BUY, 600.0)
    getattr(strategy, _SIZER).assert_called_once_with(600.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1
    order = submitted[0]
    assert order.order_side == _OrderSide.BUY and order.quantity == 3.0
    assert order.sl_trigger_price == 500.0 and order.tp_price == 800.0


def test_v3_flat_with_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    strategy._on_signal(_OrderSide.BUY, 600.0)
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_same_side_signal_does_not_add():
    strategy, calls, _ = _harness(long=True, open_orders=[object()])
    strategy._on_signal(_OrderSide.BUY, 600.0)
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, open_orders=[object()])
    strategy._on_signal(_OrderSide.SELL, 600.0)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.long = False
    strategy.on_position_closed(object())  # stale bracket children still open
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(600.0)
    order = _submitted(calls)[-1]
    assert order.order_side == _OrderSide.SELL
    assert order.sl_trigger_price == 700.0 and order.tp_price == 400.0
    assert strategy._deferred_entry is None


def test_v3_unprotected_position_after_restart_latches_reduce_only_close():
    strategy, calls, state = _harness(short=True)
    strategy._on_signal(_OrderSide.BUY, 600.0)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()
    calls.clear()
    state.short, state.inflight = False, [object()]
    strategy._on_signal(_OrderSide.BUY, 600.0)
    assert calls == [("cancel_all", "TEST")]
    state.inflight = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_rejected_sizing_submits_nothing():
    strategy, calls, _ = _harness()
    setattr(strategy, _SIZER, _Mock(return_value=None))
    strategy._on_signal(_OrderSide.BUY, 600.0)
    assert calls == []


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._deferred_entry = (_OrderSide.SELL, 600.0)
    strategy.on_stop()
    assert strategy._deferred_entry is None
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]
