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
from strategies.dual_ema_volatility_difference_filter import (
    DualEmaVolatilityDifferenceFilter,
)
from strategies.dual_ema_volatility_difference_filter import (
    DualEmaVolatilityDifferenceFilterConfig,
)
from strategies.dual_ema_volatility_difference_filter import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-volatility-difference-filter"
CLS = DualEmaVolatilityDifferenceFilter
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaVolatilityDifferenceFilterConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaVolatilityDifferenceFilterConfig(**values)


class DualEmaVolatilityDifferenceFilterTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DualEmaVolatilityDifferenceFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            s1_period=100,
            take_profit_percent=1.0,
            warmup_days=45,
            initial_capital=100000.0,
            order_fraction=0.1,
        )
        strategy = DualEmaVolatilityDifferenceFilter(config)
        self.assertEqual(strategy._s2, 1000)
        self.assertEqual(float(config.order_fraction), 0.1)
        self.assertEqual(float(config.take_profit_percent), 1.0)

    def test_volatility_difference_preserves_direction_and_equal_case(self):
        upward = DualEmaVolatilityDifferenceFilter.volatility_difference(
            13.0,
            9.0,
            11.0,
            8.0,
            100,
        )
        downward = DualEmaVolatilityDifferenceFilter.volatility_difference(
            9.0,
            7.0,
            11.0,
            8.0,
            100,
        )
        equal = DualEmaVolatilityDifferenceFilter.volatility_difference(
            12.0,
            7.0,
            11.0,
            8.0,
            100,
        )
        self.assertGreater(upward, 0.0)
        self.assertLess(downward, 0.0)
        self.assertEqual(equal, 0.0)

    def test_profit_exits_require_profit_threshold_and_ma_reversal(self):
        long_exit, short_exit = DualEmaVolatilityDifferenceFilter.profit_exit_signals(
            previous_close=102.0,
            ma1=103.0,
            long_entry_price=100.0,
            short_entry_price=None,
            take_profit_percent=1.0,
        )
        self.assertTrue(long_exit)
        self.assertFalse(short_exit)

        long_exit, short_exit = DualEmaVolatilityDifferenceFilter.profit_exit_signals(
            previous_close=98.0,
            ma1=97.0,
            long_entry_price=None,
            short_entry_price=100.0,
            take_profit_percent=1.0,
        )
        self.assertFalse(long_exit)
        self.assertTrue(short_exit)

        no_long_exit, _ = DualEmaVolatilityDifferenceFilter.profit_exit_signals(
            previous_close=100.5,
            ma1=101.0,
            long_entry_price=100.0,
            short_entry_price=None,
            take_profit_percent=1.0,
        )
        self.assertFalse(no_long_exit)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = _config_from_preset()
        DualEmaVolatilityDifferenceFilter(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertNotIn("allocation_percent", strategy_data)
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: allocation_percent 10 of balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.1)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_discovery_resolves_exact_package_classes(self):
        descriptor = resolve_strategy(
            "dual_ema_volatility_difference_filter",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualEmaVolatilityDifferenceFilter)
        self.assertIs(descriptor.config_cls, DualEmaVolatilityDifferenceFilterConfig)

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


def _harness(*, side=None, avg=100.0, open_orders=(), actions=None):
    """``side`` is None (flat), "long" or "short"; ``actions`` is the delayed signal tuple."""
    calls = []
    state = SimpleNamespace(side=side, avg=avg, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=5.0),
        id="strategy",
        signal_bar_type="signal",
        instrument=object(),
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
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _long_entry_price=None,
        _short_entry_price=None,
        _exit_pending=False,
        _pending_entry=None,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._advance = lambda bar, trade: actions
    strategy._quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_stop_is_scaled_and_fails_closed():
    hit = module.stop_hit
    assert hit(is_long=True, avg_entry_price=100.0, high=101.0, low=95.0, stop_loss_pct=5.0)
    assert not hit(is_long=True, avg_entry_price=100.0, high=101.0, low=95.01, stop_loss_pct=5.0)
    assert hit(is_long=False, avg_entry_price=100.0, high=105.0, low=99.0, stop_loss_pct=5.0)
    assert not hit(is_long=False, avg_entry_price=100.0, high=104.99, low=99.0, stop_loss_pct=5.0)
    assert hit(is_long=True, avg_entry_price=None, high=1.0, low=1.0, stop_loss_pct=5.0)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="long", avg=100.0, actions=(False, True, False, False))
    strategy.on_bar(_bar(low=94.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=101.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(side="long", avg=100.0, actions=(False, True, False, False))
    strategy._long_entry_price = 100.0
    strategy.on_bar(_bar(low=99.0, close=99.5))
    assert calls == [("close", "TEST", True)]
    strategy._quantity.assert_not_called()
    assert strategy._long_entry_price is None
    state.orders = [object()]
    strategy.on_order_canceled(object())
    strategy._quantity.assert_not_called()
    state.side, state.orders = None, []
    strategy.on_position_closed(object())
    strategy._quantity.assert_called_once_with(99.5)
    orders = _submitted(calls)
    assert len(orders) == 1 and orders[0].order_side == OrderSide.SELL
    assert strategy._short_entry_price == 99.5


def test_flat_entry_sizes_once_and_pending_blocks():
    strategy, calls, _ = _harness(actions=(True, False, False, False))
    strategy.on_bar(_bar())
    strategy._quantity.assert_called_once_with(105.0)
    assert _submitted(calls)[0].order_side == OrderSide.BUY
    assert strategy._long_entry_price == 105.0
    strategy, calls, _ = _harness(actions=(True, False, False, False), open_orders=[object()])
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == []


def test_source_take_profit_exit_is_reduce_only():
    strategy, calls, _ = _harness(side="short", avg=100.0, actions=(False, False, False, True))
    strategy.on_bar(_bar(high=101.0))
    assert calls == [("close", "TEST", True)]


if __name__ == "__main__":
    unittest.main()
