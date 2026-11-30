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
from strategies.dynamic_position_rebalancing_trend_tracking_system import (
    DynamicPositionRebalancingTrendTrackingSystem,
    DynamicPositionRebalancingTrendTrackingSystemConfig,
)
from strategies.dynamic_position_rebalancing_trend_tracking_system import (
    strategy as _sizing_module,
)
from strategies.dynamic_position_rebalancing_trend_tracking_system.strategy import (
    _SignalState,
    _TurtleTrendSignals,
    volatility_size_multiplier,
)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicPositionRebalancingTrendTrackingSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=10,
            breakout_length=20,
            enable_long=True,
            enable_short=True,
            enable_trend=False,
            enable_breakout=True,
            stop_multiple=2.0,
            trail_length=10,
            annual_risk_target_pct=15.0,
            initial_capital=50000.0,
            warmup_days=12,
        )
        DynamicPositionRebalancingTrendTrackingSystem(config)

    def test_breakout_uses_only_prior_bars(self):
        signals = _TurtleTrendSignals(10, 5, 5)
        for value in range(1, 6):
            state = signals.update(float(value + 1), float(value), float(value) + 0.5)
            self.assertIsNone(state.breakout_signal)
        state = signals.update(20.0, 19.0, 6.0)
        self.assertGreaterEqual(state.breakout_signal, 10.0)

    def test_entry_direction_preserves_thresholds_and_toggles(self):
        config = DynamicPositionRebalancingTrendTrackingSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            enable_trend=True,
            enable_breakout=False,
        )
        strategy = DynamicPositionRebalancingTrendTrackingSystem(config)
        long_state = _SignalState(None, 2.1, 1.9, None, 1.0, 10.0)
        short_state = _SignalState(None, -1.1, -0.9, None, 1.0, 10.0)
        self.assertEqual(strategy._entry_direction(long_state), 1)
        self.assertEqual(strategy._entry_direction(short_state), -1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = document["strategy"]
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = DynamicPositionRebalancingTrendTrackingSystemConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        DynamicPositionRebalancingTrendTrackingSystem(config)

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dynamic_position_rebalancing_trend_tracking_system",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicPositionRebalancingTrendTrackingSystem)
        self.assertIs(descriptor.config_cls, DynamicPositionRebalancingTrendTrackingSystemConfig)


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
        result = DynamicPositionRebalancingTrendTrackingSystem._qty(strategy, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "dynamic-position-rebalancing-trend-tracking-system"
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


INSTRUMENT = InstrumentId.from_str("HYPEUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def test_volatility_multiplier_is_bounded_by_one():
    assert volatility_size_multiplier(15.0, 30.0) == pytest.approx(0.5)
    assert volatility_size_multiplier(15.0, 5.0) == 1.0
    assert volatility_size_multiplier(15.0, 0.0) == 0.0


def test_maximum_multiplier_stays_inside_exposure_cap(capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    quantity = _size(strategy, size_multiplier=1.0)
    assert float(quantity) * 200.0 <= c.initial_capital * c.max_equivalent_leverage
    assert _event(capsys)["event"] == "order_sizing.approved"
    half = _size(strategy, size_multiplier=0.5)
    assert float(half) == pytest.approx(float(quantity) / 2.0, abs=0.01)


def _live(**kw):
    strategy = DynamicPositionRebalancingTrendTrackingSystem(
        DynamicPositionRebalancingTrendTrackingSystemConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, initial_capital=50000.0,
            order_fraction=1.0),
    )
    strategy.instrument = object()
    strategy._qty = Mock(return_value=_px(1.0))
    harness = _Harness(strategy, **kw)
    side = kw.get("side", "flat")
    net = {"long": 1.0, "short": -1.0, "flat": 0.0}
    harness.portfolio.net_position = lambda ident: net[harness.state["side"]]
    return strategy, harness


def _hour_bar(*, high: float = 101.0, low: float = 99.0, close: float = 100.0):
    return SimpleNamespace(bar_type=BAR_TYPE, high=_px(high), low=_px(low), close=_px(close))


def _state(breakout: float | None = None):
    return _SignalState(breakout, None, None, 0.0, 2.0, 30.0)


def test_range_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="long")
    strategy._entry_price = 100.0
    strategy._entry_stop_range = 2.0
    strategy._advance = lambda bar, trade: _state(breakout=20.0)
    with harness:
        strategy.on_bar(_hour_bar(low=96.0))  # 100 - 2 x 2
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_hour_bar(low=99.0))  # still long: keep closing
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.on_bar(_hour_bar(low=99.0))  # flat and nothing pending: clear, no entry
        assert not strategy._exit_pending
        assert not [c for c in harness.calls if c[0] == "submit"]
    strategy._qty.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    strategy._advance = lambda bar, trade: _state(breakout=20.0)
    with harness:
        strategy.on_bar(_hour_bar())
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._qty.assert_not_called()


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, harness = _live(side="long")
    strategy._advance = lambda bar, trade: _state(breakout=-20.0)
    with harness:
        strategy.on_bar(_hour_bar())
        assert harness.calls == [("close", True)]
        strategy._qty.assert_not_called()
        event = SimpleNamespace(instrument_id=INSTRUMENT)
        harness.state["side"] = "flat"
        strategy.on_position_closed(event)
        strategy._qty.assert_called_once_with(100.0, 0.5)
        submitted = harness.calls[-1][1]
        assert harness.calls[-1][0] == "submit"
        assert submitted["order_side"] == _sizing_module.OrderSide.SELL


def test_restart_rebuilds_range_stop_from_avg_px_open_and_latches_without_record():
    strategy, harness = _live(side="long", avg=110.0)
    strategy._advance = lambda bar, trade: _state()
    with harness:
        strategy.on_bar(_hour_bar(low=107.0))  # rebuilt stop 110 - 2 x 2 = 106
        assert (strategy._entry_price, strategy._entry_stop_range) == (110.0, 2.0)
        assert harness.calls == [] and not strategy._exit_pending
        strategy.on_bar(_hour_bar(low=105.0))  # rebuilt stop triggers the latch
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
    orphan, orphan_harness = _live(side="long")
    orphan._advance = lambda bar, trade: _state(breakout=20.0)
    orphan_harness.cache.positions_open = lambda **kw: []
    with orphan_harness:
        orphan.on_bar(_hour_bar())
    assert orphan_harness.calls == ["cancel", ("close", True)] and orphan._exit_pending
    orphan._qty.assert_not_called()


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE, "initial_capital": 50000.0,
            "order_fraction": 1.0}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionRebalancingTrendTrackingSystem(
            DynamicPositionRebalancingTrendTrackingSystemConfig(
                **{**base, "order_fraction": 0.5}, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionRebalancingTrendTrackingSystem(
            DynamicPositionRebalancingTrendTrackingSystemConfig(
                **base, max_total_exposure_fraction=1.5))


if __name__ == "__main__":
    unittest.main()
