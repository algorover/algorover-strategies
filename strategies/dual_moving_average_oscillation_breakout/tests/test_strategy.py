from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_oscillation_breakout.strategy import BarSignal
from strategies.dual_moving_average_oscillation_breakout.strategy import (
    DualMovingAverageOscillationBreakout,
)
from strategies.dual_moving_average_oscillation_breakout.strategy import (
    DualMovingAverageOscillationBreakoutConfig,
)
from strategies.dual_moving_average_oscillation_breakout.strategy import SignalCalculator
from strategies.dual_moving_average_oscillation_breakout.strategy import select_entry_action


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def source_default_config(**overrides) -> DualMovingAverageOscillationBreakoutConfig:
    """Construct the representable FMZ defaults independently of the preset."""
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        "period": 20,
        "allow_long": True,
        "allow_short": True,
        "use_color_bar": True,
        "use_crypto_bottom": True,
        "use_rsi": True,
        "use_min_max": True,
        "warmup_days": 110,
        "initial_capital": 100000.0,
        "order_fraction": 1.0,
    }
    values.update(overrides)
    return DualMovingAverageOscillationBreakoutConfig(**values)


class DualMovingAverageOscillationBreakoutTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_strategy(self) -> None:
        strategy = DualMovingAverageOscillationBreakout(source_default_config())
        self.assertEqual(strategy.config.period, 20)
        self.assertTrue(strategy.config.allow_long)
        self.assertTrue(strategy.config.allow_short)
        self.assertTrue(strategy.config.use_color_bar)
        self.assertTrue(strategy.config.use_crypto_bottom)
        self.assertTrue(strategy.config.use_rsi)
        self.assertTrue(strategy.config.use_min_max)
        self.assertEqual(float(strategy.config.order_fraction), 1.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualMovingAverageOscillationBreakoutConfig(**values)
        strategy = DualMovingAverageOscillationBreakout(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertGreaterEqual(strategy.config.warmup_days, 1)
        self.assertGreater(payload["backtest"]["days"], 0)

    def test_fast_rsi_bottom_generates_long_signal(self) -> None:
        calculator = SignalCalculator(period=20)
        signals = []
        for close in (100.0, 99.0, 98.0, 97.0):
            signals.append(
                calculator.update(
                    open_price=close + 1.0,
                    high=close + 1.0,
                    low=close - 1.0,
                    close=close,
                    use_color_bar=True,
                    use_crypto_bottom=False,
                    use_rsi=True,
                    use_min_max=True,
                ),
            )
        self.assertEqual(signals[-1].fast_rsi, 0.0)
        self.assertTrue(signals[-1].long)

    def test_disabled_rsi_does_not_create_rsi_entry(self) -> None:
        calculator = SignalCalculator(period=20)
        signal = None
        for close in (100.0, 99.0, 98.0, 97.0):
            signal = calculator.update(
                open_price=close + 1.0,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                use_color_bar=True,
                use_crypto_bottom=False,
                use_rsi=False,
                use_min_max=True,
            )
        assert signal is not None
        self.assertFalse(signal.long)

    def test_source_statement_order_gives_short_signal_priority(self) -> None:
        signal = BarSignal(long=True, short=True, fast_rsi=0.0, trend=-1)
        self.assertEqual(
            select_entry_action(signal=signal, allow_long=True, allow_short=True),
            "SHORT",
        )
        self.assertEqual(
            select_entry_action(signal=signal, allow_long=True, allow_short=False),
            "LONG",
        )

    def test_invalid_period_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DualMovingAverageOscillationBreakout(source_default_config(period=1))
        with self.assertRaises(ValueError):
            DualMovingAverageOscillationBreakout(source_default_config(warmup_days=10))

    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        package = importlib.import_module("strategies.dual_moving_average_oscillation_breakout")
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DualMovingAverageOscillationBreakoutConfig])
        self.assertEqual(strategies, [DualMovingAverageOscillationBreakout])

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "dual_moving_average_oscillation_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls, DualMovingAverageOscillationBreakout)
        self.assertEqual(resolved.config_cls, DualMovingAverageOscillationBreakoutConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_moving_average_oscillation_breakout import strategy as strategy_module

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy = DualMovingAverageOscillationBreakout


def _preset() -> dict:
    return json.loads((PACKAGE_DIR / "configs/default.json").read_text())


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 1.0 * 0.95 / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-oscillation-breakout"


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
    tree = ast.parse((PACKAGE_DIR / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    signal = signal or BarSignal(long=False, short=False, fast_rsi=None, trend=None)
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal_state=lambda bar: signal,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


LONG = BarSignal(long=True, short=False, fast_rsi=1.0, trend=1)
SHORT = BarSignal(long=False, short=True, fast_rsi=50.0, trend=-1)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=LONG)
    Strategy.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=SHORT)
    Strategy.on_bar(stub, _bar(102.0, 98.0, 99.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=SHORT)
    Strategy.on_bar(stub2, _bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_aligned_signal_does_not_pyramid():
    stub, calls, _ = _bar_stub(signal=SHORT)
    Strategy.on_bar(stub, _bar(102.0, 98.0, 99.0))
    assert calls == [("enter", OrderSide.SELL, 99.0)]
    stub2, calls2, _ = _bar_stub(short=True, signal=SHORT)
    Strategy.on_bar(stub2, _bar(102.0, 98.0, 99.0))
    assert calls2 == []


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, signal=SHORT, avg_px_open=100.0)
    Strategy.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_long_stop_boundary_and_short_stop_use_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _bar(101.0, 90.01, 95.0))
    assert calls == []
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(short, _bar(109.99, 99.0, 105.0))
    assert short_calls == []
    Strategy.on_bar(short, _bar(110.0, 99.0, 105.0))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=LONG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(source_default_config(**overrides))


def test_preset_matches_venue_and_manifest():
    preset = _preset()
    values = dict(preset["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    strategy = Strategy(DualMovingAverageOscillationBreakoutConfig(**values))
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_DIR / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
