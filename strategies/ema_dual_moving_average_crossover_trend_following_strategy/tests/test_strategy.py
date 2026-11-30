from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.trading.strategy import Strategy

from strategies.ema_dual_moving_average_crossover_trend_following_strategy import __all__
from strategies.ema_dual_moving_average_crossover_trend_following_strategy.strategy import (
    EmaDualMovingAverageCrossoverTrendFollowingStrategy,
)
from strategies.ema_dual_moving_average_crossover_trend_following_strategy.strategy import (
    EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig,
)
from strategies.ema_dual_moving_average_crossover_trend_following_strategy.strategy import (
    crossover_action,
)


class CrossoverActionTest(unittest.TestCase):
    def test_enters_long_only_on_upward_crossover_while_flat(self) -> None:
        self.assertEqual(crossover_action(99.0, 100.0, 101.0, 100.0, False), "ENTER_LONG")
        self.assertIsNone(crossover_action(99.0, 100.0, 101.0, 100.0, True))
        self.assertIsNone(crossover_action(101.0, 100.0, 102.0, 100.0, False))

    def test_closes_long_only_on_downward_crossover_while_long(self) -> None:
        self.assertEqual(crossover_action(101.0, 100.0, 99.0, 100.0, True), "CLOSE_LONG")
        self.assertIsNone(crossover_action(101.0, 100.0, 99.0, 100.0, False))
        self.assertIsNone(crossover_action(99.0, 100.0, 98.0, 100.0, True))

    def test_equal_previous_values_can_start_a_cross(self) -> None:
        self.assertEqual(crossover_action(100.0, 100.0, 101.0, 100.0, False), "ENTER_LONG")
        self.assertEqual(crossover_action(100.0, 100.0, 99.0, 100.0, True), "CLOSE_LONG")


class IndicatorTest(unittest.TestCase):
    def test_source_ema_periods_initialize_after_twenty_one_bars(self) -> None:
        fast = ExponentialMovingAverage(9)
        slow = ExponentialMovingAverage(21)
        for close in range(20):
            fast.update_raw(float(close))
            slow.update_raw(float(close))
        self.assertTrue(fast.initialized)
        self.assertFalse(slow.initialized)

        fast.update_raw(20.0)
        slow.update_raw(20.0)
        self.assertTrue(slow.initialized)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "EmaDualMovingAverageCrossoverTrendFollowingStrategy",
                "EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig",
            ],
        )
        self.assertTrue(
            issubclass(EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig, StrategyConfig),
        )
        self.assertTrue(
            issubclass(EmaDualMovingAverageCrossoverTrendFollowingStrategy, Strategy),
        )

    def test_recommended_preset_and_marketplace_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text())
        metadata = json.loads((package_dir / "marketplace.json").read_text())

        self.assertEqual(
            config["strategy"]["instrument_id"],
            config["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            config["strategy"]["bar_type"],
            config["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(config["backtest"]["days"], 90)
        self.assertTrue(metadata["version"])



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_dual_moving_average_crossover_trend_following_strategy import (
    strategy as strategy_module,
)

PACKAGE = Path(__file__).resolve().parents[1]
STRATEGY = EmaDualMovingAverageCrossoverTrendFollowingStrategy
INSTRUMENT = "BNBUSDT-PERP.BINANCE"
BAR = BarType.from_str("BNBUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = STRATEGY._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed quantity 1 BNB at the median daily close 588.86 USDT.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        588.86 / 100000.0, abs=1e-6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_period": 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, positions=None,
              cross=(False, False)):
    calls = []
    default = [SimpleNamespace(avg_px_open=avg_px_open, is_long=True)] if long else []
    state = {"positions": default if positions is None else positions, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        slow_ema=SimpleNamespace(initialized=True, value=100.0),
        fast_ema=SimpleNamespace(value=101.0 if cross[0] else 102.0),
        previous_fast=99.0 if cross[0] else 101.0, previous_slow=100.0,
        _update_indicators=lambda bar: None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_open_position"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_from_actual_entry_cancels_and_closes_reduce_only_with_latch():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY.on_bar(stub, _market_bar(92.01, 95.0))
    assert calls == []
    STRATEGY.on_bar(stub, _market_bar(92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_with_open_position_rebuilds_stop_from_average_entry():
    # Fresh strategy state (no stored stop) still protects a live long from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    STRATEGY.on_bar(stub, _market_bar(183.9, 185.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, positions=[])
    STRATEGY.on_bar(stub, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, cross=(True, False))
    stub._exit_pending = True
    STRATEGY.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    STRATEGY.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_crossover_exit_closes_reduce_only_without_entry_sizing():
    stub, calls, _ = _bar_stub(long=True)
    stub.fast_ema = SimpleNamespace(value=99.0)
    stub.previous_fast = 101.0
    STRATEGY.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
