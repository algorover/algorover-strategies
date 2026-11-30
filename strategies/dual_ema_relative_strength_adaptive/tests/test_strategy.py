import ast
import json
import unittest
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_relative_strength_adaptive import (
    DualEmaRelativeStrengthAdaptive,
)
from strategies.dual_ema_relative_strength_adaptive import (
    DualEmaRelativeStrengthAdaptiveConfig,
)
from strategies.dual_ema_relative_strength_adaptive import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-relative-strength-adaptive"
CLS = DualEmaRelativeStrengthAdaptive


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaRelativeStrengthAdaptiveConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaRelativeStrengthAdaptiveConfig(**values)


class DualEmaRelativeStrengthAdaptiveTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return DualEmaRelativeStrengthAdaptiveConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        config = self.make_config(
            fast_ema_period=13,
            slow_ema_period=21,
            rsi_period=14,
            rsi_entry_threshold=60.0,
            rsi_exit_threshold=50.0,
            relative_strength_period=55,
            recent_high_period=5,
            order_fraction=1.0,
            warmup_days=260,
        )
        strategy = DualEmaRelativeStrengthAdaptive(config)
        self.assertEqual(strategy.config.fast_ema_period, 13)
        self.assertEqual(strategy.config.slow_ema_period, 21)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.relative_strength_period, 55)

    def test_source_boolean_precedence_keeps_ema_cross_independent_of_rsi(self):
        strategy = DualEmaRelativeStrengthAdaptive(
            self.make_config(
                fast_ema_period=2,
                slow_ema_period=3,
                rsi_period=2,
                relative_strength_period=2,
            ),
        )
        signals = None
        for close in (5.0, 4.0, 3.0, 6.0):
            signals = strategy._advance_values(high=close, close=close)
        self.assertIsNotNone(signals)
        self.assertTrue(signals.ema_cross_entry)
        self.assertTrue(signals.enter_long)

    def test_recent_high_reentry_preserves_current_bar_high_inclusion(self):
        strategy = DualEmaRelativeStrengthAdaptive(
            self.make_config(
                fast_ema_period=2,
                slow_ema_period=3,
                rsi_period=2,
                relative_strength_period=2,
            ),
        )
        for close in (1.0, 2.0, 3.0, 4.0, 5.0):
            signals = strategy._advance_values(high=close, close=close)
            if signals is not None:
                self.assertFalse(signals.recent_high_reentry)

    def test_exit_thresholds_are_strict(self):
        config = self.make_config()
        self.assertLess(config.rsi_exit_threshold, config.rsi_entry_threshold)
        with self.assertRaises(ValueError):
            DualEmaRelativeStrengthAdaptive(
                self.make_config(
                    rsi_entry_threshold=50.0,
                    rsi_exit_threshold=50.0,
                ),
            )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualEmaRelativeStrengthAdaptiveConfig(**values)
        DualEmaRelativeStrengthAdaptive(config)

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, config.relative_strength_period)
        venue = preset["backtest"]["venues"][market["venue"]]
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
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "dual_ema_relative_strength_adaptive",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualEmaRelativeStrengthAdaptive)
        self.assertIs(resolved.config_cls, DualEmaRelativeStrengthAdaptiveConfig)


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
        result = CLS._quantity(strategy, price)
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


def _bar(low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, long=False, avg=100.0, open_orders=(), signals=(False, False), stop_loss_pct=10.0):
    calls = []
    state = SimpleNamespace(long=long, avg=avg, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=stop_loss_pct),
        id="strategy",
        signal_bar_type="signal",
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_flat=lambda ident: not state.long,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg)] if state.long else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _exit_pending=False,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._advance = lambda bar: (
        None if signals is None
        else SimpleNamespace(enter_long=signals[0], exit_long=signals[1])
    )
    strategy._quantity = Mock(return_value=3.0)
    return strategy, calls, state


def test_stop_hit_uses_actual_average_fill_scaled_and_fails_closed():
    assert module._stop_hit(100.0, 90.0, 10.0) is True  # exact boundary
    assert module._stop_hit(100.0, 90.01, 10.0) is False
    assert module._stop_hit(None, 50.0, 10.0) is True


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(long=True, avg=100.0, signals=(True, False))
    strategy.on_bar(_bar(low=89.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=104.0))  # still long, price recovered: keep closing
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.orders = False, [object()]
    calls.clear()
    strategy.on_bar(_bar())  # flat but a working order remains
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar())  # flat and idle: latch clears, no entry on this bar
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_no_stop_above_threshold_keeps_signal_exit():
    strategy, calls, _ = _harness(long=True, avg=100.0, signals=(False, True))
    strategy.on_bar(_bar(low=95.0))
    assert calls == [("close", "TEST", True)]
    assert strategy._exit_pending is False


def test_flat_long_signal_sizes_one_opening():
    strategy, calls, _ = _harness(signals=(True, False))
    strategy.on_bar(_bar(close=105.0))
    strategy._quantity.assert_called_once_with(105.0)
    orders = [call[1] for call in calls if call[0] == "submit"]
    assert len(orders) == 1 and orders[0].order_side == OrderSide.BUY


def test_pending_order_or_open_long_blocks_new_opening():
    strategy, calls, _ = _harness(signals=(True, False), open_orders=[object()])
    strategy.on_bar(_bar())
    strategy, calls2, _ = _harness(long=True, signals=(True, False))
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == [] and calls2 == []



if __name__ == "__main__":
    unittest.main()
