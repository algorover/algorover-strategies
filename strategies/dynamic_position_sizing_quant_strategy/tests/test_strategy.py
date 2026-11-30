import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_position_sizing_quant_strategy import DynamicPositionSizingQuantStrategy
from strategies.dynamic_position_sizing_quant_strategy import DynamicPositionSizingQuantStrategyConfig
from strategies.dynamic_position_sizing_quant_strategy.strategy import crossover_direction
from strategies.dynamic_position_sizing_quant_strategy.strategy import stop_hit
from strategies.dynamic_position_sizing_quant_strategy import strategy as _sizing_module


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicPositionSizingQuantStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=14,
            slow_period=28,
        )
        strategy = DynamicPositionSizingQuantStrategy(config)
        self.assertEqual(strategy.config.fast_period, 14)
        self.assertEqual(strategy.config.slow_period, 28)

    def test_crossover_direction_matches_source(self):
        self.assertEqual(crossover_direction(10, 10, 11, 10), 1)
        self.assertEqual(crossover_direction(10, 10, 9, 10), -1)
        self.assertEqual(crossover_direction(11, 10, 12, 10), 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = DynamicPositionSizingQuantStrategyConfig.parse(json.dumps(strategy))
        DynamicPositionSizingQuantStrategy(config)
        # Legacy 20 ETH (floor(100000 / 5000)) at the 1860.175 median close.
        self.assertAlmostEqual(config.order_fraction, 20 * 1860.175 / 100000.0)
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertLess(config.fast_period, config.slow_period)

    def test_strategy_is_discoverable(self):
        descriptor = resolve_strategy(
            "dynamic_position_sizing_quant_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicPositionSizingQuantStrategy)
        self.assertIs(descriptor.config_cls, DynamicPositionSizingQuantStrategyConfig)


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
        result = DynamicPositionSizingQuantStrategy._qty(strategy, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "dynamic-position-sizing-quant-strategy"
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
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _live(**kw):
    strategy = DynamicPositionSizingQuantStrategy(
        DynamicPositionSizingQuantStrategyConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = object()
    strategy._enter = Mock()
    return strategy, _Harness(strategy, **kw)


def _hour_bar(*, high: float = 101.0, low: float = 99.0, close: float = 100.0):
    return SimpleNamespace(bar_type=BAR_TYPE, high=_px(high), low=_px(low), close=_px(close))


def test_stop_hit_uses_actual_average_fill_and_fails_closed():
    assert not stop_hit(100.0, 120.0, 90.01, 10.0, is_long=True)
    assert stop_hit(100.0, 120.0, 90.0, 10.0, is_long=True)
    assert not stop_hit(100.0, 109.99, 80.0, 10.0, is_long=False)
    assert stop_hit(100.0, 110.0, 80.0, 10.0, is_long=False)
    assert stop_hit(None, 100.0, 100.0, 10.0, is_long=True)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="short")
    strategy._advance = lambda bar, trade: -1
    with harness:
        strategy.on_bar(_hour_bar(high=110.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_hour_bar(high=101.0))
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.on_bar(_hour_bar())
        assert not strategy._exit_pending
    strategy._enter.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    strategy._advance = lambda bar, trade: 1
    with harness:
        strategy.on_bar(_hour_bar())
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._enter.assert_not_called()


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, harness = _live(side="short")
    strategy._advance = lambda bar, trade: 1
    with harness:
        strategy.on_bar(_hour_bar())
        assert harness.calls == [("close", True)]
        strategy._enter.assert_not_called()
        event = SimpleNamespace(instrument_id=INSTRUMENT)
        harness.state["side"] = "flat"
        strategy.on_position_closed(event)
    strategy._enter.assert_called_once_with(_sizing_module.OrderSide.BUY, 100.0)


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionSizingQuantStrategy(DynamicPositionSizingQuantStrategyConfig(
            **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionSizingQuantStrategy(DynamicPositionSizingQuantStrategyConfig(
            **base, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DynamicPositionSizingQuantStrategy(DynamicPositionSizingQuantStrategyConfig(
            **base, stop_loss_pct=0.01))


if __name__ == "__main__":
    unittest.main()
