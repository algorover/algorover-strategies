import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_ema_crossover_rsi_trend_confirmation import DynamicEmaCrossoverRsiTrendConfirmationStrategy
from strategies.dynamic_ema_crossover_rsi_trend_confirmation import DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import crossover_signals
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import exit_reason
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import source_exit_levels
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import update_ema


class DynamicEmaCrossoverRsiTrendConfirmationStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.dynamic_ema_crossover_rsi_trend_confirmation",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "DynamicEmaCrossoverRsiTrendConfirmationStrategy",
                "DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig",
            ],
        )
        self.assertTrue(
            issubclass(DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig, StrategyConfig),
        )
        self.assertTrue(issubclass(DynamicEmaCrossoverRsiTrendConfirmationStrategy, Strategy))
        descriptor = resolve_strategy(
            "dynamic_ema_crossover_rsi_trend_confirmation",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DynamicEmaCrossoverRsiTrendConfirmationStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig,
        )

    def test_explicit_source_defaults_construct(self) -> None:
        config = DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ema_period=50,
            slow_ema_period=200,
            rsi_period=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            stop_loss_ticks=50,
            take_profit_ratio=2.0,
            warmup_days=9,
        )
        self.assertIsInstance(
            DynamicEmaCrossoverRsiTrendConfirmationStrategy(config),
            Strategy,
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_ema_period)

    def test_crossover_and_rsi_confirmation_preserve_signal_direction(self) -> None:
        self.assertEqual(
            crossover_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                rsi=51.0,
            ),
            (True, False),
        )
        self.assertEqual(
            crossover_signals(
                previous_fast=101.0,
                previous_slow=100.0,
                fast=99.0,
                slow=100.0,
                rsi=49.0,
            ),
            (False, True),
        )
        self.assertEqual(
            crossover_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                rsi=50.0,
            ),
            (False, False),
        )

    def test_ema_and_literal_exit_formulas_match_source(self) -> None:
        self.assertEqual(update_ema(None, 100.0, 50), 100.0)
        self.assertAlmostEqual(update_ema(100.0, 151.0, 50), 102.0)
        self.assertEqual(
            source_exit_levels(
                signal_close=100.0,
                tick_size=0.1,
                stop_loss_ticks=50,
                take_profit_ratio=2.0,
            ),
            (95.0, 110.0),
        )

    def test_short_exit_preserves_source_long_oriented_prices(self) -> None:
        self.assertEqual(
            exit_reason(
                position_quantity=-1.0,
                bar_high=101.0,
                bar_low=99.0,
                stop_price=95.0,
                limit_price=110.0,
            ),
            "STOP_LOSS",
        )

    def test_marketplace_version_is_present(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dynamic_ema_crossover_rsi_trend_confirmation import strategy as _module
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import DynamicEmaCrossoverRsiTrendConfirmationStrategy as _Strategy
from strategies.dynamic_ema_crossover_rsi_trend_confirmation.strategy import DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "dynamic-ema-crossover-rsi-trend-confirmation"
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
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] >= 1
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
        {"order_fraction": 0.2},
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
    cfg = dict(instrument_id="TEST", bar_type="signal", stop_loss_ticks=50, take_profit_ratio=2.0)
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
    return {
        "_update_signal_state": lambda bar: (False, False),
        "rsi": _NS(initialized=True),
        "active_exit_levels": None,
        "_pending_exit_levels": {},
        "_pending_reversal": None,
        "_exit_pending": False,
    }


def _signal_harness(long_signal=False, short_signal=False, **kw):
    strategy, calls, state = _harness(
        attrs={"_update_signal_state": lambda bar: (long_signal, short_signal)}, **kw,
    )
    strategy.instrument = _NS(price_increment=_NS(as_double=lambda: 0.1), multiplier=1.0)
    return strategy, calls, state


def test_v3_flat_signal_sizes_one_opening_and_arms_levels_on_fill():
    strategy, calls, _ = _signal_harness(long_signal=True)
    strategy.on_bar(_bar(close=100.0))
    strategy._quantity.assert_called_once_with(100.0)
    (entry,) = _submitted(calls)
    assert entry.order_side == _OrderSide.BUY
    strategy.on_order_filled(_NS(client_order_id=entry.client_order_id))
    assert strategy.active_exit_levels == _pytest.approx((95.0, 110.0))


def test_v3_same_side_signal_refreshes_levels_without_resizing():
    strategy, calls, _ = _signal_harness(long_signal=True, long=True, avg=100.0)
    strategy.on_bar(_bar(low=101.0, high=102.0, close=101.0))
    strategy._quantity.assert_not_called()
    assert calls == []
    assert strategy.active_exit_levels == _pytest.approx((96.0, 111.0))


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _signal_harness(short_signal=True, open_orders=[object()])
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == []


def test_v3_source_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _signal_harness(long_signal=True, long=True, avg=100.0)
    strategy.active_exit_levels = (95.0, 110.0)
    strategy.on_bar(_bar(low=95.0, high=100.0, close=96.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=99.0, high=100.0))  # still open: keep closing, no entry
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _signal_harness(long_signal=True, short=True, avg=104.0)
    strategy.active_exit_levels = (120.0, 90.0)
    strategy.on_bar(_bar(low=99.0, high=100.0, close=100.0))
    assert calls == [("close", "TEST", True)]
    strategy._quantity.assert_not_called()  # never sized while the short is open
    strategy.on_order_canceled(_NS(client_order_id="X"))
    strategy._quantity.assert_not_called()
    state.short, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    strategy._quantity.assert_called_once_with(100.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None


def test_v3_restart_rebuilds_exit_levels_from_avg_px_open_then_stop_triggers():
    strategy, calls, _ = _signal_harness(long=True, avg=100.0)
    strategy.on_bar(_bar(low=96.0, high=100.0, close=98.0))
    assert calls == [] and strategy.active_exit_levels == _pytest.approx((95.0, 110.0))
    strategy.on_bar(_bar(low=95.0, high=99.0, close=96.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    strategy._quantity.assert_not_called()


def test_v3_restart_without_strategy_record_latch_closes_without_entry():
    strategy, calls, state = _signal_harness(short_signal=True, long=True, avg=100.0)
    state.positions = []
    strategy.on_bar(_bar(low=99.0, high=101.0, close=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy.active_exit_levels is None
    strategy._quantity.assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _signal_harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0, (95.0, 110.0))
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
