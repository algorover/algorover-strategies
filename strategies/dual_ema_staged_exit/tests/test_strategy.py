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
from strategies.dual_ema_staged_exit import DualEmaStagedExit
from strategies.dual_ema_staged_exit import DualEmaStagedExitConfig
from strategies.dual_ema_staged_exit import strategy as module
from strategies.dual_ema_staged_exit.strategy import ema_crossover_signal
from strategies.dual_ema_staged_exit.strategy import partial_exit_triggered

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-staged-exit"
CLS = DualEmaStagedExit


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaStagedExitConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaStagedExitConfig(**values)


class DualEmaStagedExitTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualEmaStagedExitConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=9,
            slow_ema_period=21,
            partial_fraction=0.5,
            profit_target_ticks=200,
            warmup_days=21,
            initial_capital=10000.0,
            order_fraction=0.1279,
        )
        strategy = DualEmaStagedExit(config)
        self.assertEqual(strategy.config.fast_ema_period, 9)
        self.assertEqual(strategy.config.slow_ema_period, 21)
        self.assertEqual(strategy.config.partial_fraction, 0.5)
        self.assertEqual(strategy.config.profit_target_ticks, 200)

    def test_crossover_signal_preserves_source_direction(self):
        self.assertEqual(ema_crossover_signal(9.0, 10.0, 11.0, 10.0), 1)
        self.assertEqual(ema_crossover_signal(11.0, 10.0, 9.0, 10.0), -1)
        self.assertEqual(ema_crossover_signal(9.0, 10.0, 9.5, 10.0), 0)

    def test_partial_exit_uses_close_and_tick_distance_for_both_sides(self):
        common = {"entry_price": 100.0, "profit_target_ticks": 200, "price_increment": 0.01}
        self.assertFalse(partial_exit_triggered(is_long=True, close=101.99, **common))
        self.assertTrue(partial_exit_triggered(is_long=True, close=102.0, **common))
        self.assertFalse(partial_exit_triggered(is_long=False, close=98.01, **common))
        self.assertTrue(partial_exit_triggered(is_long=False, close=98.0, **common))

    def test_config_rejects_invalid_period_and_partial_relationships(self):
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            DualEmaStagedExit(_config_from_preset(fast_ema_period=21, slow_ema_period=9))
        with self.assertRaisesRegex(ValueError, "partial_fraction"):
            DualEmaStagedExit(_config_from_preset(partial_fraction=1.5))

    def test_default_preset_is_loadable_and_consistent(self):
        preset = _preset()
        values = preset["strategy"]
        config = _config_from_preset()
        DualEmaStagedExit(config)
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertLessEqual(config.partial_fraction, 1.0)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertNotIn("order_quantity", values)
        self.assertNotIn("partial_quantity", values)
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old fixed 0.02 BTC at the 63939.3 USDT benchmark-window median close over 10000 x 1.
        self.assertAlmostEqual(config.order_fraction, 0.02 * 63939.3 / 10000.0, places=3)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_manifest_declarations_match_preset(self):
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
        for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        # The source opens shorts on a bearish cross.
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)

    def test_package_exports_exactly_one_concrete_config_and_strategy(self):
        import strategies.dual_ema_staged_exit as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, DualEmaStagedExitConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, DualEmaStagedExit)
        ]
        self.assertEqual(concrete_configs, [DualEmaStagedExitConfig])
        self.assertEqual(concrete_strategies, [DualEmaStagedExit])

    def test_local_discovery_resolves_package(self):
        self.assertIsNotNone(
            resolve_strategy(
                "dual_ema_staged_exit", strategies_root=Path(__file__).resolve().parents[2],
            )
        )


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
        result = CLS._entry_quantity(strategy, price)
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


def _harness(*, side=None, qty=0.0, peak=0.0, avg=100.0, open_orders=(), signal=0):
    calls = []
    state = SimpleNamespace(side=side, qty=qty, peak=peak, avg=avg, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(
            instrument_id="TEST", stop_loss_pct=10.0, partial_fraction=0.5, profit_target_ticks=200,
        ),
        id="strategy",
        signal_bar_type="signal",
        instrument=SimpleNamespace(
            price_increment=SimpleNamespace(as_double=lambda: 0.01),
            make_qty=lambda raw, round_down=False: int(raw * 100) / 100,
        ),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=state.qty, peak_qty=state.peak)]
                if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _exit_pending=False,
        _entry_price=None,
        _in_trade=False,
        _is_long=False,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._advance_emas = lambda close: signal
    strategy._entry_quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_stop_hit_uses_actual_average_fill_scaled_and_fails_closed():
    assert module.stop_hit(is_long=True, avg_entry_price=100.0, low=90.0, high=100.0,
                           stop_loss_pct=10.0) is True
    assert module.stop_hit(is_long=True, avg_entry_price=100.0, low=90.01, high=100.0,
                           stop_loss_pct=10.0) is False
    assert module.stop_hit(is_long=False, avg_entry_price=100.0, low=100.0, high=110.0,
                           stop_loss_pct=10.0) is True
    assert module.stop_hit(is_long=False, avg_entry_price=100.0, low=100.0, high=109.99,
                           stop_loss_pct=10.0) is False
    assert module.stop_hit(is_long=True, avg_entry_price=None, low=50.0, high=50.0,
                           stop_loss_pct=10.0) is True


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="long", qty=2.0, peak=2.0, avg=100.0, signal=1)
    strategy._in_trade, strategy._is_long, strategy._entry_price = True, True, 100.0
    strategy.on_bar(_bar(low=89.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=104.0))  # still long, price recovered: keep closing
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_bar())  # flat but a working order remains
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar())  # flat and idle: latch clears, no entry on this bar
    assert strategy._exit_pending is False
    assert strategy._in_trade is False
    strategy._entry_quantity.assert_not_called()


def test_short_stop_closes_reduce_only():
    strategy, calls, _ = _harness(side="short", qty=1.0, peak=1.0, avg=100.0)
    strategy._in_trade, strategy._entry_price = True, 100.0
    strategy.on_bar(_bar(low=100.0, high=111.0, close=105.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_flat_cross_sizes_one_opening_each_direction():
    strategy, calls, _ = _harness(signal=1)
    strategy.on_bar(_bar(close=105.0))
    strategy._entry_quantity.assert_called_once_with(105.0)
    assert [(o.order_side, o.quantity) for o in _submitted(calls)] == [(OrderSide.BUY, 3.0)]
    strategy, calls, _ = _harness(signal=-1)
    strategy.on_bar(_bar(close=105.0))
    assert [o.order_side for o in _submitted(calls)] == [OrderSide.SELL]


def test_pending_order_or_open_trade_blocks_new_opening():
    strategy, calls, _ = _harness(signal=1, open_orders=[object()])
    strategy.on_bar(_bar())
    strategy._entry_quantity.assert_not_called()
    assert _submitted(calls) == []


def test_opposite_cross_closes_reduce_only_without_opening():
    strategy, calls, _ = _harness(side="long", qty=2.0, peak=2.0, avg=100.0, signal=-1)
    strategy._in_trade, strategy._is_long, strategy._entry_price = True, True, 100.0
    strategy.on_bar(_bar(low=99.0, close=100.0))
    strategy._entry_quantity.assert_not_called()
    assert _submitted(calls) == []
    assert ("close", "TEST", True) in calls
    assert strategy._in_trade is False


def test_partial_exit_is_fraction_of_actual_entry_and_reduce_only():
    strategy, calls, state = _harness(side="long", qty=2.0, peak=2.0, avg=100.0)
    strategy._in_trade, strategy._is_long, strategy._entry_price = True, True, 100.0
    strategy.on_bar(_bar(low=101.0, close=103.0))
    orders = _submitted(calls)
    assert [(o.order_side, o.quantity, o.reduce_only) for o in orders] == [(OrderSide.SELL, 1.0, True)]
    strategy._entry_quantity.assert_not_called()
    # Second stage: remaining 1.0 is capped by the current actual position.
    calls.clear()
    state.qty = 0.7
    strategy.on_bar(_bar(low=101.0, close=103.0))
    assert [(o.quantity, o.reduce_only) for o in _submitted(calls)] == [(0.7, True)]


def test_partial_exit_rounding_to_zero_closes_actual_remainder():
    strategy, calls, _ = _harness(side="short", qty=0.01, peak=0.01, avg=100.0)
    strategy._in_trade, strategy._entry_price = True, 100.0
    strategy.on_bar(_bar(low=97.0, high=99.0, close=97.0))
    assert [(o.order_side, o.quantity, o.reduce_only) for o in _submitted(calls)] == [
        (OrderSide.BUY, 0.01, True)
    ]


if __name__ == "__main__":
    unittest.main()
