from __future__ import annotations

import unittest

from strategies.hma_momentum_breakthrough.strategy import HmaMomentumSignal
from strategies.hma_momentum_breakthrough.strategy import hull_moving_average
from strategies.hma_momentum_breakthrough.strategy import pine_round
from strategies.hma_momentum_breakthrough.strategy import weighted_moving_average


class MovingAverageTest(unittest.TestCase):
    def test_pine_round_uses_half_up_lengths(self) -> None:
        self.assertEqual(pine_round(2.5), 3)
        self.assertEqual(pine_round(2.49), 2)

    def test_weighted_moving_average_weights_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_hma_uses_rounded_half_and_square_root_windows(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        first_diff = 2.0 * (3.0 * 1.0 + 4.0 * 2.0 + 5.0 * 3.0) / 6.0 - 55.0 / 15.0
        second_diff = 2.0 * (4.0 * 1.0 + 5.0 * 2.0 + 6.0 * 3.0) / 6.0 - 70.0 / 15.0
        expected = (first_diff + 2.0 * second_diff) / 3.0
        self.assertAlmostEqual(hull_moving_average(values, 5), expected)


class HmaMomentumSignalTest(unittest.TestCase):
    def test_rising_lagged_hma_requires_three_moves_and_daily_breakout(self) -> None:
        signal = HmaMomentumSignal(hma_length=1)
        decisions = [signal.update(source=value, close=value + 10.0) for value in [100.0, 101.0, 102.0, 103.0, 104.0]]
        self.assertIsNone(decisions[-2].entry)
        self.assertEqual(decisions[-1].trend, "UP")
        self.assertEqual(decisions[-1].entry, "LONG")

    def test_short_condition_preserves_source_threshold_without_negation(self) -> None:
        signal = HmaMomentumSignal(hma_length=1)
        decisions = [signal.update(source=value, close=value - 10.0) for value in [100.0, 99.95, 99.9, 99.85, 99.8]]
        self.assertEqual(decisions[-1].trend, "DOWN")
        self.assertEqual(decisions[-1].entry, "SHORT")

    def test_entry_uses_previous_source_change_but_current_close(self) -> None:
        signal = HmaMomentumSignal(hma_length=1)
        values = [100.0, 101.0, 102.0, 103.0]
        for value in values:
            signal.update(source=value, close=value + 10.0)
        decision = signal.update(source=104.0, close=0.0)
        self.assertEqual(decision.trend, "UP")
        self.assertIsNone(decision.entry)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.hma_momentum_breakthrough import strategy as strategy_module  # noqa: E402
from strategies.hma_momentum_breakthrough.strategy import HmaDecision  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.HmaMomentumBreakthrough
CONFIG_CLS = strategy_module.HmaMomentumBreakthroughConfig
SLUG = "hma-momentum-breakthrough"
# Legacy fixed 1 BTC at the 2026-05-22..2026-08-20 median BTCUSDT daily close 63939.3.
LEGACY_NOTIONAL = 1.0 * 63939.3 / 100000.0


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss_usd": 0.5},
    {"source": "vwap"}, {"signal_bar_spec": "1-HOUR-LAST-INTERNAL"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in ("stop_loss_pct", "stop_loss_usd"):
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
NONE = HmaDecision(None, None)
GO_LONG = HmaDecision("UP", "LONG")
GO_SHORT = HmaDecision("DOWN", "SHORT")
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_stage", "_unrealized_pnl"]


def _bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, decision=NONE, avg_px_open=100.0,
          qty=1.0, open_positions=None):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, is_long=long,
                                  quantity=SimpleNamespace(as_double=lambda: qty))]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, source="close",
                               stop_loss_pct=15.0, stop_loss_usd=10000.0, take_profit_usd=500.0),
        signal=SimpleNamespace(update=lambda **kw: decision),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, bar):
    Strategy._process_bar(stub, bar, allow_orders=True)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_entry_is_sized_once():
    stub, calls, _ = _stub(decision=GO_LONG)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", "LONG", 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(long=True, decision=GO_SHORT, avg_px_open=100.0, qty=0.001)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("SHORT", 100.0)
    state["positions"], state["long"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "SHORT", 100.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(short=True, decision=GO_LONG, qty=0.001)
    _run(stub, _bar(101.0, 99.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _stub(short=True, decision=GO_LONG, qty=0.001)
    _run(stub2, _bar(101.0, 99.0, 100.0))
    state2["positions"], state2["short"] = [], False
    stub2._has_pending_orders = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_pct_stop_uses_actual_average_entry_and_latches_without_entry():
    level = 100.0 * (100.0 - 15.0) / 100.0
    stub, calls, _ = _stub(long=True, decision=GO_SHORT, qty=0.001)
    _run(stub, _bar(101.0, level + 0.01, 99.0))
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _stub(long=True, decision=GO_SHORT, qty=0.001)
    _run(stub, _bar(101.0, level, 99.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_pct_stop_uses_actual_average_entry():
    level = 100.0 * (100.0 + 15.0) / 100.0
    stub, calls, _ = _stub(short=True, qty=0.001)
    _run(stub, _bar(level - 0.01, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    _run(stub, _bar(level, 99.0, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_pnl_thresholds_close_reduce_only():
    # Unrealized PnL -10010 < -stop_loss_usd closes (above the 15% stop); +501 closes.
    stub, calls, _ = _stub(long=True, qty=1000.0, avg_px_open=100.0)
    _run(stub, _bar(101.0, 89.0, 89.99))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False
    stub, calls, _ = _stub(long=True, qty=100.0, avg_px_open=100.0)
    _run(stub, _bar(106.0, 99.0, 105.01))
    assert calls == [("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, qty=100.0, avg_px_open=100.0)
    _run(stub, _bar(106.0, 99.0, 104.99))
    assert calls == []


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed_via_latch():
    # After a restart the stop is re-derived from the cached avg_px_open every bar.
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, qty=0.001)
    _run(stub, _bar(101.0, 85.0, 90.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    # A net position without a strategy position record cannot be protected: close it.
    stub, calls, _ = _stub(long=True, open_positions=[])
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, avg_px_open=0.0, qty=0.001)
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, decision=GO_LONG)
    stub._exit_pending = True
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    stub._has_pending_orders = lambda: False
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == "LONG"


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _stub(long=True, decision=GO_LONG, qty=0.001)
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert calls == []


def test_trend_exit_without_entry_closes_reduce_only():
    stub, calls, _ = _stub(long=True, decision=HmaDecision("DOWN", None), qty=0.001)
    _run(stub, _bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_historical_bars_never_trade():
    stub, calls, _ = _stub(decision=GO_LONG)
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=False)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
