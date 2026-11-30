import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_regression_channel import DynamicRegressionChannel
from strategies.dynamic_regression_channel import DynamicRegressionChannelConfig
from strategies.dynamic_regression_channel.strategy import crossed_down
from strategies.dynamic_regression_channel.strategy import crossed_up
from strategies.dynamic_regression_channel import strategy as _sizing_module
from strategies.dynamic_regression_channel.strategy import linear_regression_endpoint


class DynamicRegressionChannelTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(DynamicRegressionChannelConfig, StrategyConfig))
        self.assertTrue(issubclass(DynamicRegressionChannel, Strategy))

    def test_source_defaults_are_constructible(self) -> None:
        config = DynamicRegressionChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.slope_ema_period, 21)
        self.assertEqual(config.stop_ema_period, 13)
        self.assertEqual(config.slope_length, 21)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.initial_capital, 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DynamicRegressionChannelConfig.parse(json.dumps(strategy))
        DynamicRegressionChannel(config)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.slope_ema_period + config.slope_length)

    def test_linear_regression_matches_endpoint_of_a_line(self) -> None:
        self.assertAlmostEqual(linear_regression_endpoint([1.0, 3.0, 5.0, 7.0]), 7.0)
        self.assertAlmostEqual(linear_regression_endpoint([4.0, 4.0, 4.0]), 4.0)
        with self.assertRaisesRegex(ValueError, "at least two"):
            linear_regression_endpoint([1.0])

    def test_pivot_crosses_preserve_source_strictness(self) -> None:
        self.assertTrue(crossed_up(11.0, 10.0, 10.0, 10.0))
        self.assertFalse(crossed_up(10.0, 10.0, 10.0, 9.0))
        self.assertTrue(crossed_down(9.0, 10.0, 10.0, 10.0))
        self.assertFalse(crossed_down(10.0, 10.0, 10.0, 11.0))

    def test_percent_of_equity_sizing_maps_to_order_fraction(self) -> None:
        preset = json.loads((Path(__file__).parents[1] / "configs" / "default.json").read_text())
        values = preset["strategy"]
        # Legacy allocation_pct 10 == leverage 1 x order_fraction 0.1.
        self.assertAlmostEqual(values["leverage"] * values["order_fraction"], 0.10)


PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(_sizing_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicRegressionChannel._qty(strategy, 100.0, **kwargs)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(
        leverage=leverage,
        max_equivalent_leverage=max(leverage, _preset()["max_equivalent_leverage"]),
    )
    c = strategy.config
    quantity = _size(strategy)
    assert float(quantity) == pytest.approx(
        c.initial_capital * leverage * c.order_fraction / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-regression-channel"
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "balance_free", "account_for_venue"}]
    assert reads == []


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    backtest = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]
    for venue in backtest["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue["default_leverage"] == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0


def _px(value: float):
    return SimpleNamespace(as_double=lambda: value)


class _Harness:
    """Patch portfolio/cache/order hooks on a real strategy instance."""

    def __init__(self, strategy, *, side: str = "flat", avg: float = 100.0, pending: bool = False):
        self.strategy = strategy
        self.state = {"side": side, "pending": pending, "avg": avg}
        self.calls = []
        state = self.state
        self.portfolio = SimpleNamespace(
            is_net_long=lambda ident: state["side"] == "long",
            is_net_short=lambda ident: state["side"] == "short",
            is_flat=lambda ident: state["side"] == "flat",
        )
        self.cache = SimpleNamespace(
            positions_open=lambda **kw: ([SimpleNamespace(
                avg_px_open=state["avg"], quantity=_px(1.0),
                side=SimpleNamespace(name="LONG" if state["side"] == "long" else "SHORT"),
            )] if state["side"] != "flat" else []),
            orders_open=lambda **kw: [object()] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
            instrument=lambda ident: strategy.instrument,
        )

    def __enter__(self):
        cls = type(self.strategy)
        self._patches = [
            patch.object(cls, "portfolio", property(lambda s: self.portfolio)),
            patch.object(cls, "cache", property(lambda s: self.cache)),
            patch.object(cls, "order_factory", property(
                lambda s: SimpleNamespace(market=lambda **kw: kw))),
            patch.object(self.strategy, "cancel_all_orders", lambda *a, **k: self.calls.append("cancel")),
            patch.object(self.strategy, "close_all_positions",
                         lambda ident, reduce_only=False, **k: self.calls.append(("close", reduce_only))),
            patch.object(self.strategy, "submit_order", lambda order, *a, **k: self.calls.append(("submit", order))),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self._patches):
            item.stop()


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _live(**kw):
    strategy = DynamicRegressionChannel(
        DynamicRegressionChannelConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = SimpleNamespace(make_price=lambda value: value)
    strategy._qty = Mock(return_value=_px(1.0))
    strategy._update_indicators = lambda close: True
    strategy._regression_reversal = lambda: (False, False)
    harness = _Harness(strategy, **kw)
    return strategy, harness


def _bar(close: float, *, high: float | None = None, low: float | None = None):
    return SimpleNamespace(bar_type=BAR_TYPE, close=_px(close),
                           high=_px(close + 1.0 if high is None else high),
                           low=_px(close - 1.0 if low is None else low))


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="short")
    strategy.short_signal = True
    strategy.short_stop_level = 105.0
    with harness:
        strategy.on_bar(_bar(106.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_bar(100.0))  # recovered but still short: keep closing
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.short_entry_level = 120.0  # an entry would otherwise be allowed
        strategy.on_bar(_bar(100.0))
        assert not strategy._exit_pending
    strategy._qty.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    with harness:
        strategy.on_bar(_bar(100.0))
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._qty.assert_not_called()


def test_reversal_closes_without_opening_while_opposite_side_open():
    strategy, harness = _live(side="long")
    strategy._regression_reversal = lambda: (False, True)
    strategy.long_signal = True
    strategy.long_stop_level = 50.0
    with harness:
        strategy.on_bar(_bar(100.0))
    assert harness.calls == [("close", True)]
    strategy._qty.assert_not_called()


def test_flat_limit_entry_is_sized_at_limit_price():
    strategy, harness = _live(side="flat")
    strategy.short_signal = True
    strategy.short_entry_level = 101.0
    factory = SimpleNamespace(limit=lambda **kw: {"type": "limit", **kw})
    with harness, patch.object(type(strategy), "order_factory", property(lambda s: factory)):
        strategy.on_bar(_bar(100.0))
    strategy._qty.assert_called_once_with(101.0)
    order = harness.calls[-1][1]
    assert order["type"] == "limit" and order["price"] == 101.0
    assert order["order_side"] == _sizing_module.OrderSide.SELL


def test_restart_without_stop_level_latches_reduce_only_close_before_warmup():
    strategy, harness = _live(side="long")
    strategy._update_indicators = lambda close: False  # warm-up after restart
    with harness:
        strategy.on_bar(_bar(100.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy._update_indicators = lambda close: True
        strategy.long_signal = True
        strategy.long_entry_level = 90.0
        strategy.on_bar(_bar(100.0))  # still long: keep closing, never enter
        assert harness.calls[-2:] == ["cancel", ("close", True)]
        harness.state["side"] = "flat"
        strategy.on_bar(_bar(100.0))
        assert not strategy._exit_pending
    strategy._qty.assert_not_called()
    orphan, orphan_harness = _live(side="short")
    orphan.short_stop_level = 110.0
    orphan_harness.cache.positions_open = lambda **kw: []
    with orphan_harness:
        orphan.on_bar(_bar(100.0))
    assert orphan_harness.calls == ["cancel", ("close", True)] and orphan._exit_pending


def test_shutdown_cancels_and_closes_reduce_only():
    strategy, harness = _live(side="long")
    with harness, patch.object(strategy, "unsubscribe_bars", lambda *a, **k: None):
        strategy.on_stop()
    assert harness.calls == ["cancel", ("close", True)]


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicRegressionChannel(DynamicRegressionChannelConfig(
            **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicRegressionChannel(DynamicRegressionChannelConfig(
            **base, max_total_exposure_fraction=1.5))


if __name__ == "__main__":
    unittest.main()
