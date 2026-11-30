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
from strategies.dual_ema_stochastic_rsi_trend_following import (
    DualEmaStochasticRsiTrendFollowing,
    DualEmaStochasticRsiTrendFollowingConfig,
)
from strategies.dual_ema_stochastic_rsi_trend_following import strategy as module
from strategies.dual_ema_stochastic_rsi_trend_following.strategy import _entry_signals

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-stochastic-rsi-trend-following"
CLS = DualEmaStochasticRsiTrendFollowing
CONFIG_CLS = DualEmaStochasticRsiTrendFollowingConfig
ENTRY_SIGNAL = "_signals"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return CONFIG_CLS(**values)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualEmaStochasticRsiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            ema_fast_period=9,
            ema_slow_period=21,
            rsi_period=14,
            stochastic_rsi_period=14,
            stochastic_smoothing_period=3,
            oversold=20.0,
            overbought=80.0,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = DualEmaStochasticRsiTrendFollowing(config)
        self.assertEqual(config.ema_fast_period, 9)
        self.assertEqual(config.ema_slow_period, 21)
        self.assertIsInstance(strategy, DualEmaStochasticRsiTrendFollowing)

    def test_signal_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(
            _entry_signals(9.0, 10.0, 11.0, 10.0, 19.9, 20.0, 80.0),
            (True, False),
        )
        self.assertEqual(
            _entry_signals(11.0, 10.0, 9.0, 10.0, 80.1, 20.0, 80.0),
            (False, True),
        )
        self.assertEqual(
            _entry_signals(9.0, 10.0, 11.0, 10.0, 20.0, 20.0, 80.0),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DualEmaStochasticRsiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_period, config.ema_slow_period)
        self.assertLess(config.oversold, config.overbought)
        CLS(config)
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertNotIn("notional_fraction", strategy)
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.3)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_ema_stochastic_rsi_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualEmaStochasticRsiTrendFollowing)
        self.assertIs(descriptor.config_cls, DualEmaStochasticRsiTrendFollowingConfig)


STOP_PARAM = "stop_loss_pct"
LONG_SIGNAL = (True, False)
SHORT_SIGNAL = (False, True)
INVALID_OVERRIDES = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"leverage": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.0001},
    {"stop_loss_pct": 100.0},
]


def _init_state(strategy):
    strategy._exit_pending = False
    strategy._pending_reversal = None


def _stub_signals(strategy, signals):
    strategy._signals = SimpleNamespace(update=lambda close: signals)


class ManifestTests(unittest.TestCase):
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
        constraints = definitions[STOP_PARAM]["constraints"]
        self.assertTrue(
            constraints.get("minimum", 0) > 0 or constraints.get("exclusive_minimum", -1) >= 0
        )
        profile = manifest["execution_profile"]
        leverage = preset["strategy"]["leverage"]
        self.assertEqual(profile["default_leverage"], leverage)
        self.assertEqual(profile["required_leverage"], leverage)
        self.assertGreaterEqual(profile["maximum_supported_leverage"], leverage)
        for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        # The source opens shorts, so the declaration must allow shorting.
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)


@pytest.mark.parametrize("overrides", INVALID_OVERRIDES)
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


def _harness(*, side=None, qty=1.0, avg=100.0, open_orders=(), signals=None):
    calls = []
    state = SimpleNamespace(side=side, qty=qty, avg=avg, orders=list(open_orders))
    config = dict(_preset()["strategy"])
    config["instrument_id"] = "TEST"
    strategy = SimpleNamespace(
        config=SimpleNamespace(**config),
        id="strategy",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value, make_qty=lambda v, **kw: v),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            order=lambda client_order_id: None,
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=state.qty,
                                 is_long=state.side == "long")]
                if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
            stop_market=lambda **kw: SimpleNamespace(kind="stop", is_closed=False, **kw),
            limit=lambda **kw: SimpleNamespace(kind="limit", is_closed=False, **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    _init_state(strategy)
    _stub_signals(strategy, signals)
    strategy._entry_quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _entries(calls):
    return [call[1] for call in calls if call[0] == "submit" and call[1].kind == "market"
            and not getattr(call[1], "reduce_only", False)]


def test_stop_hit_scaled_boundaries_and_fails_closed():
    stop = module._stop_hit
    assert stop(is_long=True, avg_entry_price=100.0, low=95.0, high=100.0, stop_loss_pct=5.0)
    assert not stop(is_long=True, avg_entry_price=100.0, low=95.01, high=100.0, stop_loss_pct=5.0)
    assert stop(is_long=False, avg_entry_price=100.0, low=100.0, high=105.0, stop_loss_pct=5.0)
    assert not stop(is_long=False, avg_entry_price=100.0, low=100.0, high=104.99, stop_loss_pct=5.0)
    assert stop(is_long=True, avg_entry_price=None, low=1.0, high=1.0, stop_loss_pct=5.0)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="long", avg=100.0, signals=LONG_SIGNAL)
    strategy.on_bar(_bar(low=50.0, high=101.0, close=60.0))
    assert ("close", "TEST", True) in calls
    assert ("cancel_all", "TEST") in calls
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=100.0, high=101.0, close=100.5))  # still long: keep closing
    assert ("close", "TEST", True) in calls
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_bar())  # flat but a working order remains
    assert ("close", "TEST", True) not in calls
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar())  # flat and idle: latch clears, no entry on this bar
    assert strategy._exit_pending is False
    strategy._entry_quantity.assert_not_called()
    assert _entries(calls) == []


def test_short_stop_closes_reduce_only():
    strategy, calls, _ = _harness(side="short", avg=100.0, signals=SHORT_SIGNAL)
    strategy.on_bar(_bar(low=99.0, high=200.0, close=150.0))
    assert ("close", "TEST", True) in calls
    assert strategy._exit_pending is True
    strategy._entry_quantity.assert_not_called()


def test_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(signals=LONG_SIGNAL)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    strategy._entry_quantity.assert_called_once_with(105.0)
    entries = _entries(calls)
    assert len(entries) == 1 and entries[0].order_side == OrderSide.BUY


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(signals=LONG_SIGNAL, open_orders=[object()])
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    strategy._entry_quantity.assert_not_called()
    assert _entries(calls) == []


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(side="short", avg=105.0, signals=LONG_SIGNAL)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    assert ("close", "TEST", True) in calls
    strategy._entry_quantity.assert_not_called()
    assert _entries(calls) == []
    # Close fill still reported while a working order remains: no opening yet.
    state.side, state.orders = None, [object()]
    strategy.on_position_closed(object())
    strategy._entry_quantity.assert_not_called()
    # Flat with no working orders: the pending reversal opens once.
    state.orders = []
    strategy.on_position_closed(object())
    strategy._entry_quantity.assert_called_once_with(105.0)
    entries = _entries(calls)
    assert len(entries) == 1 and entries[0].order_side == OrderSide.BUY
    strategy.on_position_closed(object())
    assert strategy._entry_quantity.call_count == 1


if __name__ == "__main__":
    unittest.main()
