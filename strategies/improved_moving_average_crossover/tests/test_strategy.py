from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.improved_moving_average_crossover.strategy import ImprovedMovingAverageCrossoverConfig
from strategies.improved_moving_average_crossover.strategy import RollingSMA
from strategies.improved_moving_average_crossover.strategy import SignalDirection
from strategies.improved_moving_average_crossover.strategy import signal_direction


class ImprovedMovingAverageCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = ImprovedMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_period=9,
            slow_period=21,
            trend_period=50,
            warmup_days=1,
        )

        self.assertEqual(config.fast_period, 9)
        self.assertEqual(config.slow_period, 21)
        self.assertEqual(config.trend_period, 50)

    def test_signal_requires_both_upward_crossovers_on_same_bar(self) -> None:
        self.assertIs(
            signal_direction(11.0, 10.0, 9.0, 8.0, 9.0, 10.0),
            SignalDirection.LONG,
        )
        self.assertIsNone(signal_direction(11.0, 10.0, 9.0, 8.0, 9.0, 8.0))
        self.assertIsNone(signal_direction(11.0, 10.0, 9.0, 12.0, 9.0, 10.0))

    def test_signal_requires_both_downward_crossovers_on_same_bar(self) -> None:
        self.assertIs(
            signal_direction(8.0, 9.0, 10.0, 12.0, 11.0, 10.0),
            SignalDirection.SHORT,
        )
        self.assertIsNone(signal_direction(8.0, 9.0, 10.0, 12.0, 11.0, 12.0))
        self.assertIsNone(signal_direction(8.0, 9.0, 10.0, 8.0, 11.0, 10.0))

    def test_rolling_sma_uses_exact_period_window(self) -> None:
        average = RollingSMA(3)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertIsNone(average.value)
        average.update_raw(3.0)
        self.assertEqual(average.value, 2.0)
        average.update_raw(6.0)
        self.assertEqual(average.value, 11.0 / 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = ImprovedMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            trend_period=strategy["trend_period"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertGreater(config.fast_period, 0)
        self.assertGreater(config.slow_period, 0)
        self.assertGreater(config.trend_period, 0)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, max(config.fast_period, config.slow_period, config.trend_period))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.improved_moving_average_crossover import strategy as strategy_module
from strategies.improved_moving_average_crossover.strategy import ImprovedMovingAverageCrossover

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str(f"{INSTRUMENT}-1-MINUTE-LAST-EXTERNAL")
STRATEGY = ImprovedMovingAverageCrossover


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = STRATEGY._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 5.0 * 0.0639 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "improved-moving-average-crossover"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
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


def _bar_stub(*, long=False, short=False, pending=False, direction=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions,
           "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), previous_averages=(1.0, 1.0, 1.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_averages=lambda close: (2.0, 2.0, 2.0),
        _has_pending_orders=lambda: box["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_enter_or_reverse"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, box, direction


def _run(stub, direction, high, low, close):
    bar = SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                          low=SimpleNamespace(as_double=lambda: low),
                          close=SimpleNamespace(as_double=lambda: close))
    with patch.object(strategy_module, "signal_direction", return_value=direction):
        STRATEGY.on_bar(stub, bar)


def test_flat_signal_enters_and_aligned_signal_is_ignored():
    stub, calls, _, _ = _bar_stub()
    _run(stub, strategy_module.SignalDirection.SHORT, 101.0, 99.0, 100.0)
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _, _ = _bar_stub(long=True)
    _run(stub2, strategy_module.SignalDirection.LONG, 101.0, 99.0, 100.0)
    assert calls2 == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, box, _ = _bar_stub(short=True)
    _run(stub, strategy_module.SignalDirection.LONG, 102.0, 98.0, 101.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    box["positions"] = []
    STRATEGY.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _, _ = _bar_stub(long=True)
    _run(stub, strategy_module.SignalDirection.SHORT, 102.0, 98.0, 99.0)
    STRATEGY.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, box2, _ = _bar_stub(long=True)
    _run(stub2, strategy_module.SignalDirection.SHORT, 102.0, 98.0, 99.0)
    box2["positions"] = []
    box2["pending"] = True
    STRATEGY.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _, _ = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, strategy_module.SignalDirection.SHORT, 101.0, 95.0, 95.5)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _, _ = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, None, 104.99, 99.0, 104.0)
    assert calls == []
    _run(stub, None, 105.0, 99.0, 104.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_strategy_record_is_closed():
    stub, calls, _, _ = _bar_stub(long=True, open_positions=[])
    _run(stub, None, 101.0, 99.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, box, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _run(stub, strategy_module.SignalDirection.LONG, 101.0, 99.0, 100.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    box["pending"] = False
    _run(stub, strategy_module.SignalDirection.LONG, 101.0, 99.0, 100.0)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return ImprovedMovingAverageCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.1},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    venues = list(preset["backtest"]["venues"].values()) + [
        venue for variant in preset["backtest"]["venue_variants"].values()
        for venue in variant["venues"].values()]
    for venue in venues:
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage == strategy.config.leverage
    # Legacy 1 BTC at the median BTCUSDT daily close 63939.3 (2026-05-22..2026-08-20).
    assert strategy.config.order_fraction == pytest.approx(63939.3 / (100000.0 * 10.0), abs=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
