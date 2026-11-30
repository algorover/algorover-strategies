import ast
import json
import unittest
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_ema_spread_breakout import DualEmaSpreadBreakout
from strategies.dual_ema_spread_breakout import DualEmaSpreadBreakoutConfig
from strategies.dual_ema_spread_breakout.strategy import _entry_direction
from strategies.dual_ema_spread_breakout.strategy import _spread_pct
from strategies.dual_ema_spread_breakout import strategy as module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-spread-breakout"
CLS = DualEmaSpreadBreakout


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaSpreadBreakoutConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaSpreadBreakoutConfig(**values)


class DualEmaSpreadBreakoutTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualEmaSpreadBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
            diff_minimum=0.95,
            fast_period=13,
            slow_period=26,
        )
        strategy = DualEmaSpreadBreakout(config)

        self.assertEqual(strategy.config.diff_minimum, 0.95)
        self.assertEqual(strategy.config.fast_period, 13)
        self.assertEqual(strategy.config.slow_period, 26)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_spread_matches_source_formula_on_both_sides(self) -> None:
        self.assertAlmostEqual(_spread_pct(101.0, 100.0), 1.0)
        self.assertAlmostEqual(_spread_pct(100.0, 101.0), 1.0)

    def test_entry_direction_preserves_long_and_short_rules(self) -> None:
        self.assertEqual(_entry_direction(102.0, 101.0, 100.0, 0.95), 1)
        self.assertEqual(_entry_direction(99.0, 100.0, 101.0, 0.95), -1)
        self.assertEqual(_entry_direction(101.0, 100.9, 100.0, 0.95), 0)
        self.assertEqual(_entry_direction(100.5, 101.0, 100.0, 0.95), 0)

    def test_threshold_is_strictly_greater_than_source_default(self) -> None:
        slow = 100.0
        fast = slow * 1.0095
        threshold = _spread_pct(fast, slow)
        self.assertEqual(_entry_direction(102.0, fast, slow, threshold), 0)

    def test_invalid_configuration_is_rejected(self) -> None:
        common = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
        }
        with self.assertRaisesRegex(ValueError, "fast_period"):
            DualEmaSpreadBreakout(
                DualEmaSpreadBreakoutConfig(
                    **common,
                    fast_period=26,
                    slow_period=26,
                ),
            )

        config = DualEmaSpreadBreakoutConfig(**common, order_fraction=1.01)
        with self.assertRaisesRegex(ValueError, "order_fraction"):
            DualEmaSpreadBreakout(config)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = _preset()
        market = preset["backtest"]["markets"][0]
        venue = preset["backtest"]["venues"][market["venue"]]
        config = _config_from_preset()
        DualEmaSpreadBreakout(config)

        self.assertLess(config.fast_period, config.slow_period)
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])
        self.assertNotIn("order_size_pct", preset["strategy"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: order_size_pct 100 of balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.95)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dual_ema_spread_breakout as package

        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, StrategyConfig)
        ]
        strategy_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, Strategy)
        ]

        self.assertEqual(config_types, [DualEmaSpreadBreakoutConfig])
        self.assertEqual(strategy_types, [DualEmaSpreadBreakout])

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
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        for variant in [preset["backtest"], *preset["backtest"]["venue_variants"].values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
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


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), close_fills=False, fast=100.0):
    calls = []
    state = SimpleNamespace(long=long, short=short, avg=avg, orders=list(open_orders))

    def close_all(ident, reduce_only):
        calls.append(("close", ident, reduce_only))
        if close_fills:
            state.long = state.short = False
            strategy.on_position_closed(object())

    strategy = SimpleNamespace(
        config=SimpleNamespace(
            instrument_id="TEST", bar_type="signal", stop_loss_pct=5.0, diff_minimum=0.75,
        ),
        id="strategy",
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg)] if (state.long or state.short) else []
            ),
        ),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=close_all,
        _fast_ema=SimpleNamespace(initialized=True, value=fast),
        _slow_ema=SimpleNamespace(initialized=True, value=fast / 1.02),
        _exit_pending=False,
        _pending_entry=None,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._update_indicators = lambda bar: None
    strategy._entry_quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_stop_hit_is_scaled_two_sided_and_fails_closed():
    assert module._stop_hit(100.0, long=True, low=95.0, high=99.0, stop_loss_pct=5.0) is True
    assert module._stop_hit(100.0, long=True, low=95.01, high=99.0, stop_loss_pct=5.0) is False
    assert module._stop_hit(100.0, long=False, low=99.0, high=105.0, stop_loss_pct=5.0) is True
    assert module._stop_hit(100.0, long=False, low=99.0, high=104.99, stop_loss_pct=5.0) is False
    assert module._stop_hit(None, long=True, low=99.0, high=99.0, stop_loss_pct=5.0) is True


def test_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_bar(low=94.0, high=99.0, close=98.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=101.0, high=104.0))  # recovered but still long
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.orders = False, [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar(close=110.0))  # long signal, but the latch bar never opens
    assert strategy._exit_pending is False
    strategy._entry_quantity.assert_not_called()


def test_short_stop_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_bar(low=99.0, high=105.5, close=104.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_signal_exit_kept_without_stop():
    strategy, calls, _ = _harness(long=True, avg=100.0, fast=104.0)
    strategy.on_bar(_bar(low=99.0, high=104.0, close=103.0))  # close < fast, spread passes but no entry
    assert calls == [("close", "TEST", True)]
    assert strategy._exit_pending is False


def test_flat_long_signal_sizes_one_opening():
    strategy, calls, _ = _harness()
    strategy.on_bar(_bar(close=105.0))
    strategy._entry_quantity.assert_called_once_with(105.0)
    orders = _submitted(calls)
    assert len(orders) == 1 and orders[0].order_side == OrderSide.BUY


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    strategy.on_bar(_bar(close=105.0))
    strategy._entry_quantity.assert_not_called()
    assert calls == []


def test_reversal_does_not_open_while_opposite_side_open():
    strategy, calls, _ = _harness(short=True, avg=104.0)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    assert calls == [("close", "TEST", True)]
    strategy._entry_quantity.assert_not_called()
    assert strategy._pending_entry == (OrderSide.BUY, 105.0)
    strategy.on_order_canceled(object())  # still short: must not open
    strategy._entry_quantity.assert_not_called()


def test_reversal_opens_after_flat_with_no_orders():
    strategy, calls, _ = _harness(short=True, avg=104.0, close_fills=True)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    strategy._entry_quantity.assert_called_once_with(105.0)
    assert calls[0] == ("close", "TEST", True)
    assert _submitted(calls)[0].order_side == OrderSide.BUY


if __name__ == "__main__":
    unittest.main()
