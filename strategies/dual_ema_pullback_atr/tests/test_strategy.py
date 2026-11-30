from __future__ import annotations

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_pullback_atr.strategy import DualEmaPullbackAtr
from strategies.dual_ema_pullback_atr.strategy import DualEmaPullbackAtrConfig
from strategies.dual_ema_pullback_atr.strategy import crossover_signal
from strategies.dual_ema_pullback_atr.strategy import fixed_exit_prices
from strategies.dual_ema_pullback_atr.strategy import next_trailing_stop
from strategies.dual_ema_pullback_atr import strategy as module


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-pullback-atr"
CLS = DualEmaPullbackAtr
SIZER = "_position_quantity"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaPullbackAtrConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaPullbackAtrConfig(**values)


def make_config(**overrides) -> DualEmaPullbackAtrConfig:
    """Build a focused strategy configuration."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return DualEmaPullbackAtrConfig(**values)


class DualEmaPullbackAtrTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = make_config(
            fast_ema_period=38,
            slow_ema_period=62,
            atr_period=14,
            atr_multiplier=2.0,
            stop_loss_pct=5.0,
            take_profit_pct=20.0,
            order_fraction=1.0,
            warmup_days=11,
        )
        strategy = DualEmaPullbackAtr(config)
        self.assertEqual(strategy.config.fast_ema_period, 38)
        self.assertEqual(strategy.config.slow_ema_period, 62)

    def test_signal_preserves_long_and_short_direction(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_close=99.0,
                close=101.0,
                fast_ema=100.0,
                slow_ema=95.0,
            ),
            "LONG",
        )
        self.assertEqual(
            crossover_signal(
                previous_close=101.0,
                close=99.0,
                fast_ema=100.0,
                slow_ema=105.0,
            ),
            "SHORT",
        )

    def test_signal_requires_cross_and_matching_ema_trend(self) -> None:
        self.assertIsNone(
            crossover_signal(
                previous_close=101.0,
                close=102.0,
                fast_ema=100.0,
                slow_ema=95.0,
            ),
        )
        self.assertIsNone(
            crossover_signal(
                previous_close=99.0,
                close=101.0,
                fast_ema=100.0,
                slow_ema=105.0,
            ),
        )

    def test_fixed_exits_are_symmetric(self) -> None:
        self.assertEqual(
            fixed_exit_prices(
                entry_price=100.0,
                is_long=True,
                stop_loss_pct=5.0,
                take_profit_pct=20.0,
            ),
            (95.0, 120.0),
        )
        self.assertEqual(
            fixed_exit_prices(
                entry_price=100.0,
                is_long=False,
                stop_loss_pct=5.0,
                take_profit_pct=20.0,
            ),
            (105.0, 80.0),
        )

    def test_atr_stop_moves_only_in_the_favorable_direction(self) -> None:
        first = next_trailing_stop(
            close=110.0,
            atr=4.0,
            atr_multiplier=2.0,
            entry_price=100.0,
            is_long=True,
            previous_stop=None,
        )
        second = next_trailing_stop(
            close=105.0,
            atr=4.0,
            atr_multiplier=2.0,
            entry_price=100.0,
            is_long=True,
            previous_stop=first,
        )
        self.assertEqual(first, 102.0)
        self.assertEqual(second, first)

    def test_invalid_periods_warmup_and_sizing_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            DualEmaPullbackAtr(make_config(fast_ema_period=62, slow_ema_period=62))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            DualEmaPullbackAtr(make_config(warmup_days=10))
        with self.assertRaisesRegex(ValueError, "order_fraction"):
            DualEmaPullbackAtr(make_config(order_fraction=1.1))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        strategy = DualEmaPullbackAtr(DualEmaPullbackAtrConfig(**strategy_values))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertLess(strategy.config.fast_ema_period, strategy.config.slow_ema_period)
        venue = preset["backtest"]["venues"][market["venue"]]
        config = strategy.config
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 1.0 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.95)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_manifest_declarations_match_preset(self) -> None:
        manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
        preset = _preset()
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions.keys(), preset["strategy"].keys())
        for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
            self.assertEqual(definitions[name]["role"], "public_runtime")
            self.assertIs(definitions[name]["editable"], True)
        envelope = definitions["max_total_exposure_fraction"]
        self.assertEqual(envelope["role"], "strategy_private")
        self.assertIs(envelope["editable"], False)
        self.assertGreater(definitions["stop_loss_pct"]["constraints"]["minimum"], 0)
        profile = manifest["execution_profile"]
        leverage = preset["strategy"]["leverage"]
        self.assertEqual(profile["default_leverage"], leverage)
        self.assertEqual(profile["required_leverage"], leverage)
        self.assertGreaterEqual(profile["maximum_supported_leverage"], leverage)
        for variant in [preset["backtest"], *preset["backtest"]["venue_variants"].values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"leverage": 0.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.0001},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(_preset()["strategy"])
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(CLS, SIZER)(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction
    )


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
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
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# --------------------------------------------------------- order-path harness


def _bar(low=100.0, high=101.0, close=100.5):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, side=None, avg=100.0, open_orders=(), direction=None):
    calls = []
    state = SimpleNamespace(side=side, avg=avg, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(
            instrument_id="TEST", bar_type="signal", atr_period=14, atr_multiplier=2.0,
            stop_loss_pct=5.0, take_profit_pct=20.0,
        ),
        id="strategy",
        instrument=object(),
        fast_ema=SimpleNamespace(initialized=True, value=100.0),
        slow_ema=SimpleNamespace(initialized=True, value=95.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg)] if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _previous_close=100.0,
        _atr_value=1.0,
        _atr_count=14,
        _trail_stop=None,
        _entry_reference=0.0,
        _exit_pending=False,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._update_indicators = lambda bar: None
    module_signal = Mock(return_value=direction)
    strategy._sizer = Mock(return_value=3.0)
    setattr(strategy, SIZER, strategy._sizer)
    return strategy, calls, state, module_signal


def _on_bar(strategy, bar, signal):
    with patch.object(module, "crossover_signal", signal):
        strategy.on_bar(bar)


def test_long_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state, signal = _harness(side="long", avg=100.0)
    _on_bar(strategy, _bar(low=95.0, high=99.0, close=96.0), signal)  # exact 5% boundary
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    _on_bar(strategy, _bar(low=99.0, high=103.0, close=102.0), signal)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.side, state.orders = None, [object()]
    calls.clear()
    _on_bar(strategy, _bar(), signal)
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    signal.return_value = "LONG"
    _on_bar(strategy, _bar(), signal)
    assert strategy._exit_pending is False
    strategy._sizer.assert_not_called()


def test_short_stop_is_scaled_and_closes_reduce_only():
    strategy, calls, _, signal = _harness(side="short", avg=100.0)
    _on_bar(strategy, _bar(low=101.0, high=105.0, close=104.0), signal)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_opposite_signal_closes_without_opening_reverse_side():
    strategy, calls, _, signal = _harness(side="long", avg=100.0, direction="SHORT")
    _on_bar(strategy, _bar(low=99.0, high=101.0, close=99.5), signal)
    assert calls == [("close", "TEST", True)]
    strategy._sizer.assert_not_called()
    assert strategy._exit_pending is False


def test_flat_signal_sizes_one_opening_and_pending_order_blocks():
    strategy, calls, _, signal = _harness(direction="SHORT")
    _on_bar(strategy, _bar(close=99.0), signal)
    strategy._sizer.assert_called_once_with(99.0)
    orders = [call[1] for call in calls if call[0] == "submit"]
    assert len(orders) == 1 and orders[0].order_side == OrderSide.SELL
    strategy, calls, _, signal = _harness(direction="LONG", open_orders=[object()])
    _on_bar(strategy, _bar(), signal)
    strategy._sizer.assert_not_called()
    assert calls == []


if __name__ == "__main__":
    unittest.main()
