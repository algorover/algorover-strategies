from __future__ import annotations

import ast
import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_position_trailing_stop_sma_rebound as package
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import (
    DynamicPositionTrailingStopSmaRebound,
)
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import (
    DynamicPositionTrailingStopSmaReboundConfig,
)
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import dynamic_trade_size
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import is_trading_session
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import protective_prices
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import sma_rebound_signal
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import update_step_trailing_stop
from strategies.dynamic_position_trailing_stop_sma_rebound.strategy import trade_size_multiplier
from strategies.dynamic_position_trailing_stop_sma_rebound import strategy as _sizing_module


class DynamicPositionTrailingStopSmaReboundTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_defaults(self):
        config = DynamicPositionTrailingStopSmaReboundConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.fast_sma_period, 50)
        self.assertEqual(config.slow_sma_period, 200)
        self.assertEqual(config.initial_capital, 50000.0)
        self.assertEqual(config.equity_profit_threshold, 4000.0)
        self.assertEqual(config.base_trade_size, 2.0)
        self.assertEqual(config.increased_trade_size, 3.0)
        self.assertEqual(config.take_profit_risk_multiple, 2.5)

    def test_signal_preserves_cross_and_trend_direction(self):
        self.assertEqual(
            sma_rebound_signal(
                previous_close=99.0,
                close=102.0,
                previous_fast_sma=100.0,
                fast_sma=101.0,
                slow_sma=95.0,
            ),
            (True, False),
        )
        self.assertEqual(
            sma_rebound_signal(
                previous_close=102.0,
                close=98.0,
                previous_fast_sma=101.0,
                fast_sma=99.0,
                slow_sma=103.0,
            ),
            (False, True),
        )
        self.assertEqual(
            sma_rebound_signal(
                previous_close=99.0,
                close=102.0,
                previous_fast_sma=100.0,
                fast_sma=101.0,
                slow_sma=105.0,
            ),
            (False, False),
        )

    def test_session_filter_uses_source_time_zones(self):
        self.assertTrue(is_trading_session(datetime(2026, 7, 1, 14, 0, tzinfo=UTC)))
        self.assertFalse(is_trading_session(datetime(2026, 7, 1, 23, 0, tzinfo=UTC)))

    def test_dynamic_size_preserves_strict_threshold(self):
        arguments = {
            "initial_capital": 50000.0,
            "profit_threshold": 4000.0,
            "base_size": 2.0,
            "increased_size": 3.0,
        }
        self.assertEqual(dynamic_trade_size(equity=54000.0, **arguments), 2.0)
        self.assertEqual(dynamic_trade_size(equity=54000.01, **arguments), 3.0)

    def test_trailing_steps_preserve_source_gaps_and_monotonicity(self):
        self.assertEqual(
            update_step_trailing_stop(
                is_long=True,
                floating_profit_ticks=20.0,
                initial_stop=90.0,
                previous_stop=90.0,
                tick_size=0.1,
            ),
            90.5,
        )
        self.assertEqual(
            update_step_trailing_stop(
                is_long=True,
                floating_profit_ticks=30.0,
                initial_stop=90.0,
                previous_stop=90.5,
                tick_size=0.1,
            ),
            90.5,
        )
        self.assertEqual(
            update_step_trailing_stop(
                is_long=False,
                floating_profit_ticks=41.0,
                initial_stop=110.0,
                previous_stop=109.0,
                tick_size=0.1,
            ),
            108.5,
        )

    def test_take_profit_is_recomputed_from_current_stop_risk(self):
        self.assertEqual(
            protective_prices(
                is_long=True,
                entry_price=100.0,
                trailing_stop=90.0,
                risk_multiple=2.5,
            ),
            (90.0, 125.0),
        )
        self.assertEqual(
            protective_prices(
                is_long=False,
                entry_price=100.0,
                trailing_stop=110.0,
                risk_multiple=2.5,
            ),
            (110.0, 75.0),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicPositionTrailingStopSmaReboundConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_sma_period, config.slow_sma_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_sma_period)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DynamicPositionTrailingStopSmaReboundConfig])
        self.assertEqual(strategies, [DynamicPositionTrailingStopSmaRebound])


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
        result = DynamicPositionTrailingStopSmaRebound._qty(strategy, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "dynamic-position-trailing-stop-sma-rebound"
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


def test_lot_step_multiplier_is_bounded():
    kwargs = {"profit_threshold": 4000.0, "base_size": 2.0, "increased_size": 3.0}
    assert trade_size_multiplier(strategy_pnl=4000.0, **kwargs) == pytest.approx(2.0 / 3.0)
    assert trade_size_multiplier(strategy_pnl=4000.01, **kwargs) == 1.0
    assert trade_size_multiplier(strategy_pnl=-500.0, **kwargs) == pytest.approx(2.0 / 3.0)


def test_fixed_lots_map_to_median_price_fraction(capsys):
    preset = _preset()
    assert preset["order_fraction"] == pytest.approx(3 * 1860.175 / 50000.0)
    strategy = _sizing_strategy()
    full = _size(strategy)
    base = _size(strategy, size_multiplier=2.0 / 3.0)
    assert float(base) == pytest.approx(float(full) * 2.0 / 3.0, abs=0.01)


def _live(**kw):
    strategy = DynamicPositionTrailingStopSmaRebound(
        DynamicPositionTrailingStopSmaReboundConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = SimpleNamespace(
        price_increment=_px(0.01), make_price=lambda value: value,
        make_qty=lambda value, round_down=True: value,
    )
    strategy._qty = Mock(return_value=_px(1.0))
    harness = _Harness(strategy, **kw)
    harness.portfolio.realized_pnl = lambda ident: None
    harness.portfolio.unrealized_pnl = lambda ident: None
    return strategy, harness


def _snapshot_side(harness):
    side = harness.state["side"]
    return [SimpleNamespace(is_long=side == "long", avg_px_open=harness.state["avg"],
                            quantity=_px(2.0))] if side != "flat" else []


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, harness = _live(side="long", avg=100.0)
    harness.cache.positions_open = lambda **kw: _snapshot_side(harness)
    strategy._update_signal = lambda bar: (False, True)
    strategy._entry_allowed = lambda bar: True
    strategy._restart_guard = lambda close: False
    bar = SimpleNamespace(bar_type=BAR_TYPE, high=_px(101.0), low=_px(99.0), close=_px(100.0))
    with harness:
        strategy.on_bar(bar)
        assert harness.calls == ["cancel", ("close", True)]
        strategy._qty.assert_not_called()
        harness.state["side"] = "flat"
        strategy.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    strategy._qty.assert_called_once_with(100.0, pytest.approx(2.0 / 3.0))
    assert harness.calls[-1][0] == "submit"
    assert harness.calls[-1][1]["order_side"] == _sizing_module.OrderSide.SELL
    assert strategy._pending_initial_stop == 101.0


def test_deferred_entry_waits_for_pending_opening_orders():
    strategy, harness = _live(side="flat")
    harness.cache.orders_open = lambda **kw: [SimpleNamespace(is_reduce_only=False)]
    strategy._deferred_entry = (_sizing_module.OrderSide.BUY, 99.0, 100.0)
    with harness:
        strategy.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    strategy._qty.assert_not_called()


def test_protective_stop_and_target_are_reduce_only_for_actual_position():
    strategy, harness = _live(side="long", avg=100.0)
    harness.cache.positions_open = lambda **kw: _snapshot_side(harness)
    strategy._pending_initial_stop = 95.0
    submitted = []
    factory = SimpleNamespace(
        stop_market=lambda **kw: {"type": "stop", **kw},
        limit=lambda **kw: {"type": "limit", **kw},
    )
    with harness, patch.object(type(strategy), "order_factory", property(lambda s: factory)):
        strategy.on_position_opened(SimpleNamespace(instrument_id=INSTRUMENT))
        submitted = [call[1] for call in harness.calls if call[0] == "submit"]
    assert [order["type"] for order in submitted] == ["stop", "limit"]
    assert all(order["reduce_only"] for order in submitted)
    assert all(order["quantity"] == 2.0 for order in submitted)
    assert submitted[0]["trigger_price"] == 95.0
    assert submitted[1]["price"] == pytest.approx(112.5)
    strategy._qty.assert_not_called()


def test_restart_position_without_stop_state_or_record_is_latched_closed():
    for positions in (None, []):
        strategy, harness = _live(side="long", avg=100.0)
        harness.cache.positions_open = (
            (lambda **kw: _snapshot_side(harness)) if positions is None else (lambda **kw: [])
        )
        strategy._update_signal = lambda bar: (True, False)
        strategy._entry_allowed = lambda bar: True
        bar = SimpleNamespace(bar_type=BAR_TYPE, high=_px(101.0), low=_px(99.0), close=_px(100.0))
        with harness:
            strategy.on_bar(bar)  # no _initial_stop after restart / no strategy record
            assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
            harness.state["side"] = "flat"
            harness.calls.clear()
            strategy.on_bar(bar)  # flat with nothing pending: latch clears, entry resumes
        assert strategy._exit_pending is False
        assert harness.calls[0] == "cancel" and harness.calls[-1][0] == "submit"


def test_restart_tracked_stop_missing_from_venue_is_resubmitted():
    strategy, harness = _live(side="long", avg=100.0)
    harness.cache.positions_open = lambda **kw: _snapshot_side(harness)
    strategy._initial_stop = strategy._trailing_stop = 95.0
    strategy._active_exit_prices = (95.0, 112.5)
    strategy._update_signal = lambda bar: (False, False)
    factory = SimpleNamespace(stop_market=lambda **kw: {"type": "stop", **kw},
                              limit=lambda **kw: {"type": "limit", **kw})
    bar = SimpleNamespace(bar_type=BAR_TYPE, high=_px(101.0), low=_px(99.0), close=_px(100.0))
    resting = SimpleNamespace(is_reduce_only=True, order_type=_sizing_module.OrderType.STOP_MARKET)
    with harness, patch.object(type(strategy), "order_factory", property(lambda s: factory)):
        harness.cache.orders_open = lambda **kw: [resting]
        strategy.on_bar(bar)
        assert harness.calls == []  # resting stop present: nothing re-submitted
        harness.cache.orders_open = lambda **kw: []
        strategy.on_bar(bar)
    submitted = [call[1] for call in harness.calls if call[0] == "submit"]
    assert [o["type"] for o in submitted] == ["stop", "limit"]
    assert submitted[0]["trigger_price"] == 95.0 and all(o["reduce_only"] for o in submitted)


def test_restart_tracked_stop_missing_and_crossed_is_latched_not_resubmitted():
    strategy, harness = _live(side="short", avg=100.0)
    harness.cache.positions_open = lambda **kw: _snapshot_side(harness)
    strategy._initial_stop = strategy._trailing_stop = 101.0
    strategy._active_exit_prices = (101.0, 97.5)
    strategy._update_signal = lambda bar: (False, False)
    bar = SimpleNamespace(bar_type=BAR_TYPE, high=_px(103.0), low=_px(101.0), close=_px(102.0))
    with harness:
        strategy.on_bar(bar)  # dust left after the stop filled; stop level is in the market
    assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionTrailingStopSmaRebound(DynamicPositionTrailingStopSmaReboundConfig(
            **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionTrailingStopSmaRebound(DynamicPositionTrailingStopSmaReboundConfig(
            **base, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="base_trade_size"):
        DynamicPositionTrailingStopSmaRebound(DynamicPositionTrailingStopSmaReboundConfig(
            **base, base_trade_size=4.0))


def test_preset_loads_into_config_class():
    config = DynamicPositionTrailingStopSmaReboundConfig.parse(json.dumps(_preset()))
    DynamicPositionTrailingStopSmaRebound(config)
    assert config.instrument_id == INSTRUMENT


if __name__ == "__main__":
    unittest.main()
