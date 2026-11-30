from __future__ import annotations

import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_momentum_breakthrough_volatility_filter import (
    DualMomentumBreakthroughVolatilityFilterStrategy,
)
from strategies.dual_momentum_breakthrough_volatility_filter import (
    DualMomentumBreakthroughVolatilityFilterStrategyConfig,
)
from strategies.dual_momentum_breakthrough_volatility_filter.strategy import DailyVolatilityFilter
from strategies.dual_momentum_breakthrough_volatility_filter.strategy import SignalDecision
from strategies.dual_momentum_breakthrough_volatility_filter.strategy import SignalEngine
from strategies.dual_momentum_breakthrough_volatility_filter.strategy import decide_position_action


class DailyVolatilityFilterTest(unittest.TestCase):
    def test_daily_values_are_released_only_after_day_is_confirmed(self) -> None:
        engine = DailyVolatilityFilter(1, "EMA", 1)
        first = engine.update(datetime(2026, 1, 1, 1, tzinfo=UTC), 101.0, 99.0, 100.0)
        same_day = engine.update(datetime(2026, 1, 1, 23, tzinfo=UTC), 104.0, 98.0, 102.0)
        next_day = engine.update(datetime(2026, 1, 2, 1, tzinfo=UTC), 103.0, 101.0, 102.0)
        self.assertEqual(first, (None, None))
        self.assertEqual(same_day, (None, None))
        self.assertAlmostEqual(next_day[0], 6.0)
        self.assertAlmostEqual(next_day[1], 6.0 / 102.0 * 100.0)


class SignalEngineTest(unittest.TestCase):
    def test_entry_requires_dema_cross_above_and_low_daily_volatility(self) -> None:
        engine = SignalEngine(2, 4, 1, "EMA", 1)
        engine.daily_filter.confirmed_atr = 1.0
        engine.daily_filter.confirmed_ma = 20.0
        engine.update(datetime(2026, 1, 2, 1, tzinfo=UTC), 10.0, 9.0, 10.0)
        engine.update(datetime(2026, 1, 2, 2, tzinfo=UTC), 9.0, 8.0, 9.0)
        decision = engine.update(datetime(2026, 1, 2, 3, tzinfo=UTC), 12.0, 9.0, 11.0)
        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.exit_long)

    def test_cross_below_preserves_source_exit_direction(self) -> None:
        engine = SignalEngine(2, 4, 1, "EMA", 1)
        engine.daily_filter.confirmed_atr = 1.0
        engine.daily_filter.confirmed_ma = 20.0
        engine.update(datetime(2026, 1, 2, 1, tzinfo=UTC), 10.0, 9.0, 10.0)
        engine.update(datetime(2026, 1, 2, 2, tzinfo=UTC), 12.0, 10.0, 11.0)
        decision = engine.update(datetime(2026, 1, 2, 3, tzinfo=UTC), 9.0, 7.0, 8.0)
        self.assertTrue(decision.exit_long)


class PositionLifecycleTest(unittest.TestCase):
    def test_trailing_stop_only_moves_up(self) -> None:
        signal = SignalDecision(False, False, 1.0, 2.0)
        result = decide_position_action(signal, True, 100.0, 110.0, 91.0, 110.0, 90.0, 100.0, 10.0, 3000.0)
        self.assertEqual(result.trailing_stop, 99.0)
        lower = decide_position_action(signal, True, 100.0, 101.0, 99.5, 105.0, 99.0, 100.0, 10.0, 3000.0)
        self.assertEqual(lower.trailing_stop, 99.0)

    def test_stop_take_profit_and_crossunder_each_exit(self) -> None:
        neutral = SignalDecision(False, False, 1.0, 2.0)
        crossunder = SignalDecision(False, True, 1.0, 2.0)
        self.assertEqual(
            decide_position_action(neutral, True, 100.0, 105.0, 89.0, 100.0, 90.0, 100.0, 10.0, 3000.0).action,
            "EXIT",
        )
        self.assertEqual(
            decide_position_action(neutral, True, 100.0, 4001.0, 100.0, 100.0, 90.0, 100.0, 10.0, 3000.0).action,
            "EXIT",
        )
        self.assertEqual(
            decide_position_action(crossunder, True, 100.0, 105.0, 95.0, 100.0, 90.0, 100.0, 10.0, 3000.0).action,
            "EXIT",
        )


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DualMomentumBreakthroughVolatilityFilterStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            order_fraction=0.0061133,
        )
        self.assertEqual(config.dema_length, 10)
        self.assertEqual(config.ema_length, 25)
        self.assertEqual(config.atr_lookback, 14)
        self.assertEqual(config.volatility_ma_type, "EMA")
        self.assertEqual(config.volatility_ma_length, 20)
        self.assertEqual(config.trailing_stop_pct, 50.0)
        self.assertEqual(config.take_profit_pct, 3000.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualMomentumBreakthroughVolatilityFilterStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source hourly timeframe"):
            DualMomentumBreakthroughVolatilityFilterStrategy(
                DualMomentumBreakthroughVolatilityFilterStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                    initial_capital=10000.0,
                    order_fraction=0.0061133,
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy(
            "dual_momentum_breakthrough_volatility_filter",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMomentumBreakthroughVolatilityFilterStrategy)
        self.assertIs(descriptor.config_cls, DualMomentumBreakthroughVolatilityFilterStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_momentum_breakthrough_volatility_filter import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumBreakthroughVolatilityFilterStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMomentumBreakthroughVolatilityFilterStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy 1 HYPE at the benchmark-window median close 61.133 on 10000 x 1.
    assert strategy.config.order_fraction == pytest.approx(61.133 / 10000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR_TYPE = "BAR"


def _bar_stub(*, long=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    holder = {"long": long, "pending": pending,
              "signal": signal or SignalDecision(enter_long=False, exit_long=False, atr_percent=None, volatility_ma=None),
              "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if long else [])
              if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=10.0,
                               trailing_stop_pct=50.0, take_profit_pct=3000.0),
        _update_signal=lambda bar: holder["signal"],
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, trailing_stop=None, entry_price=None,
        _has_pending_orders=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("on_bar", "_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _bar(high, low, close, open_price=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR_TYPE, high=value(high), low=value(low), close=value(close),
                           open=value(close if open_price is None else open_price))


def test_added_stop_latches_reduce_only_close_until_flat_without_entry():
    stub, calls, holder = _bar_stub(long=True)
    stub.on_bar(_bar(101.0, 90.01, 95.0))
    assert calls == []
    stub.on_bar(_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], pending=True,
                  signal=SignalDecision(enter_long=True, exit_long=False, atr_percent=None, volatility_ma=None))
    stub.on_bar(_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    stub.on_bar(_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 95.0)


def test_source_crossunder_exit_latches():
    stub, calls, _ = _bar_stub(long=True, signal=SignalDecision(enter_long=False, exit_long=True, atr_percent=None, volatility_ma=None))
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.trailing_stop is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_no_add_while_long():
    stub, calls, _ = _bar_stub(long=True, signal=SignalDecision(enter_long=True, exit_long=False, atr_percent=None, volatility_ma=None))
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.005},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
