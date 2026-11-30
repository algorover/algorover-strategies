from __future__ import annotations

import ast
import json
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from strategies.five_minute_opening_breakout_atr import __all__
from strategies.five_minute_opening_breakout_atr.strategy import FiveMinuteOpeningBreakoutAtrStrategyConfig
from strategies.five_minute_opening_breakout_atr.strategy import FiveMinuteOpeningBreakoutSignal
from strategies.five_minute_opening_breakout_atr.strategy import FiveMinuteOpeningBreakoutAtrStrategy
from strategies.five_minute_opening_breakout_atr.strategy import OpeningBreakoutDecision
from strategies.five_minute_opening_breakout_atr import strategy as strategy_module


class OpeningBreakoutSignalTest(unittest.TestCase):
    def _bar(
        self,
        signal: FiveMinuteOpeningBreakoutSignal,
        end: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ):
        return signal.update(end, open_price, high, low, close)

    def test_source_defaults_are_constructible(self) -> None:
        config = FiveMinuteOpeningBreakoutAtrStrategyConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "SOLUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            atr_period=14,
            stop_loss_factor=1.0,
            take_profit_factor=1.5,
            session_hour=9,
            session_minute=30,
            initial_capital=100000.0,
            order_fraction=0.0000611,
        )
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.stop_loss_factor, 1.0)
        self.assertEqual(config.take_profit_factor, 1.5)
        self.assertEqual((config.session_hour, config.session_minute), (9, 30))

    def test_long_and_short_crosses_preserve_source_direction(self) -> None:
        day = datetime(2026, 5, 20, 9, 30, tzinfo=timezone.utc)
        long_signal = FiveMinuteOpeningBreakoutSignal()
        first = self._bar(long_signal, day + timedelta(minutes=5), 100, 101, 99, 100)
        self.assertFalse(first.enter_long)
        long_decision = self._bar(
            long_signal,
            day + timedelta(minutes=10),
            100,
            103,
            100,
            102,
        )
        self.assertTrue(long_decision.enter_long)
        self.assertFalse(long_decision.enter_short)

        short_signal = FiveMinuteOpeningBreakoutSignal()
        self._bar(short_signal, day + timedelta(minutes=5), 100, 101, 99, 100)
        short_decision = self._bar(
            short_signal,
            day + timedelta(minutes=10),
            100,
            100,
            97,
            98,
        )
        self.assertFalse(short_decision.enter_long)
        self.assertTrue(short_decision.enter_short)

    def test_atr_and_protective_levels_match_source_formulas(self) -> None:
        signal = FiveMinuteOpeningBreakoutSignal(atr_period=14)
        start = datetime(2026, 5, 20, 8, 30, tzinfo=timezone.utc)
        decision = None
        for index in range(14):
            end = start + timedelta(minutes=5 * (index + 1))
            decision = self._bar(signal, end, 100, 101, 99, 100)
        self.assertIsNotNone(decision)
        self.assertAlmostEqual(signal.atr, 2.0)
        self.assertAlmostEqual(decision.long_stop, 97.0)
        self.assertAlmostEqual(decision.long_target, 104.0)
        self.assertAlmostEqual(decision.short_stop, 103.0)
        self.assertAlmostEqual(decision.short_target, 96.0)

    def test_new_opening_candle_replaces_previous_daily_range(self) -> None:
        signal = FiveMinuteOpeningBreakoutSignal()
        first_day = datetime(2026, 5, 20, 9, 35, tzinfo=timezone.utc)
        self._bar(signal, first_day, 100, 110, 90, 100)
        second_day = first_day + timedelta(days=1)
        decision = self._bar(signal, second_day, 100, 102, 98, 100)
        self.assertEqual(decision.long_target, 108.0)

    def test_rejects_unordered_or_non_five_minute_bars(self) -> None:
        signal = FiveMinuteOpeningBreakoutSignal()
        now = datetime(2026, 5, 20, 9, 35, tzinfo=timezone.utc)
        self._bar(signal, now, 100, 101, 99, 100)
        with self.assertRaisesRegex(ValueError, "ordered"):
            self._bar(signal, now, 100, 101, 99, 100)
        with self.assertRaisesRegex(ValueError, "boundary"):
            self._bar(
                FiveMinuteOpeningBreakoutSignal(),
                now.replace(minute=36),
                100,
                101,
                99,
                100,
            )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.five_minute_opening_breakout_atr as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        FiveMinuteOpeningBreakoutAtrStrategyConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "five_minute_opening_breakout_atr",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(
            resolved.strategy_cls.__name__,
            "FiveMinuteOpeningBreakoutAtrStrategy",
        )
        self.assertEqual(
            resolved.config_cls.__name__,
            "FiveMinuteOpeningBreakoutAtrStrategyConfig",
        )




# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
CLS = FiveMinuteOpeningBreakoutAtrStrategy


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
        result = CLS._qty(stub, 100.0)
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
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


def _bar_stub(*, long=False, short=False, pending=False, decision=None,
              avg_px_open=100.0, open_positions=None, stop_loss_pct=5.0, levels=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "stop_loss_pct": stop_loss_pct}
    decision = decision or OpeningBreakoutDecision()
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        signal=SimpleNamespace(update=lambda *args: decision),
        _long_stop=None, _long_target=None, _short_stop=None, _short_target=None,
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for key, value in (levels or {}).items():
        setattr(stub, key, value)
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_protective_exit_touched"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


_TS = int(datetime(2026, 5, 20, 10, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _market_bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=BAR, ts_event=_TS, open=value(close), high=value(high),
                           low=value(low), close=value(close))


def _run(stub, bar):
    CLS._process_bar(stub, bar, allow_orders=True)


LONG = OpeningBreakoutDecision(enter_long=True)
SHORT = OpeningBreakoutDecision(enter_short=True)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, decision=LONG)
    _run(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, decision=LONG)
    _run(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, decision=LONG)
    _run(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_breakout_enters_through_sizing_path_once():
    stub, calls, _ = _bar_stub(decision=SHORT)
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_source_range_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _bar_stub(long=True, decision=SHORT, levels={"_long_stop": 99.5})
    _run(stub, _market_bar(101.0, 99.4, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_stop_loss_pct_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, decision=SHORT, avg_px_open=100.0)
    _run(stub, _market_bar(101.0, 95.0, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, _market_bar(104.9, 99.0, 104.0))
    assert calls == []
    _run(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # A fresh instance has no range levels or latch; the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _run(stub, _market_bar(201.0, 190.1, 195.0))
    assert calls == []
    _run(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, decision=LONG)
    stub._exit_pending = True
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, decision=LONG)
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FiveMinuteOpeningBreakoutAtrStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.0001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"stop_loss_factor": 0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.000611)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
