from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_crossover_fibonacci_reversal.strategy import EmaCrossoverFibonacciReversal
from strategies.ema_crossover_fibonacci_reversal.strategy import EmaCrossoverFibonacciReversalConfig


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EmaCrossoverFibonacciReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = EmaCrossoverFibonacciReversal(self.config)

    def test_config_preserves_fmz_defaults(self) -> None:
        self.assertEqual(self.config.ema_period, 50)
        self.assertEqual(self.config.rsi_period, 14)
        self.assertEqual(self.config.lookback_period, 20)
        self.assertEqual(self.config.take_profit_pct, 2.0)
        self.assertEqual(self.config.stop_loss_pct, 2.0)
        self.assertEqual(self.config.entry_stop_loss_pct, 5.0)

    def test_ema_crossover_only_signals_long_above_ema(self) -> None:
        long_signal, short_signal = self.strategy._conditions(
            high=106.0,
            low=99.0,
            close=105.0,
            ema=103.0,
            previous_close=99.0,
            previous_ema=100.0,
            rsi=50.0,
            lowest_close=90.0,
            highest_high=110.0,
            lowest_low=80.0,
            fib_lower=94.0,
            fib_upper=98.0,
            rsi_oversold=30.0,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

    def test_ema_rejection_only_signals_short_below_ema(self) -> None:
        long_signal, short_signal = self.strategy._conditions(
            high=102.0,
            low=95.0,
            close=98.0,
            ema=100.0,
            previous_close=101.0,
            previous_ema=100.0,
            rsi=50.0,
            lowest_close=90.0,
            highest_high=110.0,
            lowest_low=80.0,
            fib_lower=90.0,
            fib_upper=95.0,
            rsi_oversold=30.0,
        )
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_fibonacci_zone_uses_ema_to_choose_direction(self) -> None:
        common = {
            "high": 105.0,
            "low": 95.0,
            "previous_close": 100.0,
            "previous_ema": 100.0,
            "rsi": 50.0,
            "lowest_close": 80.0,
            "highest_high": 120.0,
            "lowest_low": 80.0,
            "fib_lower": 100.0,
            "fib_upper": 104.72,
            "rsi_oversold": 30.0,
        }
        self.assertEqual(
            self.strategy._conditions(close=102.0, ema=101.0, **common),
            (True, False),
        )
        self.assertEqual(
            self.strategy._conditions(close=102.0, ema=103.0, **common),
            (False, True),
        )

    def test_exit_levels_follow_previous_close(self) -> None:
        self.strategy._exit_reference_close = 100.0
        self.assertTrue(self.strategy._exit_hit(True, high=102.0, low=99.0))
        self.assertTrue(self.strategy._exit_hit(False, high=101.0, low=98.0))
        self.assertFalse(self.strategy._exit_hit(True, high=101.99, low=98.01))

    def test_invalid_fibonacci_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fibonacci_lower"):
            EmaCrossoverFibonacciReversal(
                EmaCrossoverFibonacciReversalConfig(
                    instrument_id=self.config.instrument_id,
                    bar_type=self.config.bar_type,
                    fibonacci_lower=0.7,
                    fibonacci_upper=0.6,
                ),
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_fibonacci_reversal import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverFibonacciReversal
V3_CONFIG = strategy_module.EmaCrossoverFibonacciReversalConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-fibonacci-reversal"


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = SimpleNamespace(name="signal-bar")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, reference=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_pct=2.0, stop_loss_pct=2.0,
                               entry_stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _exit_reference_close=reference,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_entry_stop_hit", "_latch_exit", "_is_flat", "_exit_hit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 100.5)
    state["positions"] = []
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    state["positions"] = []
    stub._has_pending = lambda: True
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_entry_stop_from_average_fill_closes_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _market_bar(96.0, 95.01, 95.5))
    assert calls == []
    stub._advance = lambda bar: (False, True)
    V3_CLASS.on_bar(stub, _market_bar(96.0, 95.0, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_entry_stop_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _market_bar(104.99, 103.0, 104.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(105.0, 103.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_close_relative_exit_still_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, reference=100.0)
    V3_CLASS.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_stored_state_is_protected():
    # No exit reference after restart: the stop still comes from the cached avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, reference=None)
    V3_CLASS.on_bar(stub, _market_bar(201.0, 190.0, 191.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"entry_stop_loss_pct": 0.05},
    {"entry_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.01},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
