from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.midnight_candle_color_wpnw6x_r2 import __all__
from strategies.midnight_candle_color_wpnw6x_r2.strategy import MidnightCandleColorConfig
from strategies.midnight_candle_color_wpnw6x_r2.strategy import MidnightCandleSignal
from strategies.midnight_candle_color_wpnw6x_r2.strategy import bracket_exit_reason


class MidnightCandleSignalTest(unittest.TestCase):
    def test_green_previous_bar_enters_long_one_shifted_hour_later(self) -> None:
        signal = MidnightCandleSignal()
        before_midnight = datetime(2026, 5, 21, 4, 57, tzinfo=timezone.utc)
        self.assertIsNone(signal.update(before_midnight, 100.0, 101.0))
        self.assertIsNone(signal.update(before_midnight + timedelta(minutes=3), 90.0, 80.0))
        self.assertEqual(
            signal.update(datetime(2026, 5, 21, 6, 0, tzinfo=timezone.utc), 102.0, 103.0),
            "LONG",
        )

    def test_red_or_flat_previous_bar_enters_short(self) -> None:
        for previous_close in (99.0, 100.0):
            with self.subTest(previous_close=previous_close):
                signal = MidnightCandleSignal()
                signal.update(datetime(2026, 5, 21, 4, 57, tzinfo=timezone.utc), 100.0, previous_close)
                signal.update(datetime(2026, 5, 21, 5, 0, tzinfo=timezone.utc), 90.0, 95.0)
                self.assertEqual(
                    signal.update(datetime(2026, 5, 21, 6, 0, tzinfo=timezone.utc), 101.0, 102.0),
                    "SHORT",
                )

    def test_non_exact_clock_bar_does_not_capture_or_enter(self) -> None:
        signal = MidnightCandleSignal()
        signal.update(datetime(2026, 5, 21, 4, 58, tzinfo=timezone.utc), 100.0, 101.0)
        signal.update(datetime(2026, 5, 21, 5, 1, tzinfo=timezone.utc), 100.0, 101.0)
        self.assertIsNone(
            signal.update(datetime(2026, 5, 21, 6, 1, tzinfo=timezone.utc), 100.0, 101.0),
        )

    def test_rejects_invalid_and_unordered_bars(self) -> None:
        signal = MidnightCandleSignal()
        now = datetime(2026, 5, 21, 4, 57, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "positive"):
            signal.update(now, 0.0, 1.0)
        signal.update(now, 1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            signal.update(now, 1.0, 1.0)


class BracketExitTest(unittest.TestCase):
    def test_source_asymmetric_profit_targets_and_shared_stop(self) -> None:
        tick = 0.1
        self.assertEqual(
            bracket_exit_reason("LONG", 100.0, 105.7, 99.0, 100.0, 200 * tick, 57 * tick),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            bracket_exit_reason("SHORT", 100.0, 101.0, 95.0, 100.0, 200 * tick, 50 * tick),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            bracket_exit_reason("LONG", 100.0, 101.0, 80.0, 100.0, 200 * tick, 57 * tick),
            "STOP_LOSS",
        )

    def test_intrabar_path_resolves_bar_touching_both_levels(self) -> None:
        self.assertEqual(
            bracket_exit_reason("LONG", 102.0, 106.0, 79.0, 100.0, 20.0, 5.0),
            "TAKE_PROFIT",
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.midnight_candle_color_wpnw6x_r2 as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = MidnightCandleColorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.source_hour_shift, 5)
        self.assertEqual(config.stop_loss_ticks, 200)
        self.assertEqual(config.long_take_profit_ticks, 57)
        self.assertEqual(config.short_take_profit_ticks, 50)
        self.assertEqual(config.leverage, 10.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy_config = MidnightCandleColorConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 365)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "midnight_candle_color_wpnw6x_r2",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "MidnightCandleColorStrategy")
        self.assertEqual(resolved.config_cls.__name__, "MidnightCandleColorConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.midnight_candle_color_wpnw6x_r2 import strategy as strategy_module  # noqa: E402
from strategies.midnight_candle_color_wpnw6x_r2.strategy import MidnightCandleColorStrategy  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = MidnightCandleColorStrategy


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=20.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 10.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 20.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "midnight-candle-color-wpnw6x-r2"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": leg}
    elif kind == "reservation":
        kwargs = {"reserved": leg}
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


def _bar_stub(*, side=None, pending=False, direction=None, avg_px_open=100.0,
              reference=None, open_positions=None):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg),
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        signal=SimpleNamespace(update=lambda *a: calls.append(("signal",)) or direction),
        _exit_reference_close=reference, _exit_pending=False, _deferred_entry=None,
        _position_side=lambda: state["side"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda d, price: calls.append(("enter", d, price)),
    )
    for name in ("_latch_exit", "_average_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(open_, high, low, close):
    return SimpleNamespace(ts_event=1_780_000_000_000_000_000,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar):
    Cls._process_bar(stub, bar, allow_orders=True)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(direction="SHORT")
    _run(stub, _bar(100.0, 100.1, 99.9, 100.0))
    assert _orders(calls) == [("enter", "SHORT", 100.0)]
    assert stub._exit_reference_close == 100.0


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side="LONG", direction="SHORT", reference=100.0)
    _run(stub, _bar(100.0, 100.1, 99.9, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("SHORT", 100.0)
    # Still open: nothing opens.
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = ("SHORT", 100.0)
    state["side"] = None
    state["pending"] = True
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = ("SHORT", 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "SHORT", 100.0)


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    # Long reference 100, 200 ticks of 0.01 -> stop 98.0.
    stub, calls, state = _bar_stub(side="LONG", reference=100.0)
    _run(stub, _bar(99.0, 99.5, 98.01, 99.0))
    assert _orders(calls) == []
    _run(stub, _bar(99.0, 99.5, 98.0, 98.5))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["side"] = None
    state["positions"] = []
    state["pending"] = True
    stub.signal.update = lambda *a: "LONG"
    _run(stub, _bar(99.0, 99.5, 98.5, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(99.0, 99.5, 98.5, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 99.0)


def test_signal_state_advances_on_every_bar_including_exit_bars():
    stub, calls, _ = _bar_stub(side="SHORT", reference=100.0)
    _run(stub, _bar(101.0, 102.0, 100.5, 101.5))  # short stop 102.0 touched
    assert calls.count(("signal",)) == 1


def test_restart_without_reference_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _bar_stub(side="LONG", reference=None, avg_px_open=100.0)
    _run(stub, _bar(99.5, 99.9, 98.5, 99.0))
    assert stub._exit_reference_close == 100.0
    assert _orders(calls) == []
    _run(stub, _bar(99.0, 99.2, 97.9, 98.2))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side="SHORT", reference=None, open_positions=[])
    _run(stub, _bar(100.0, 100.1, 99.9, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MidnightCandleColorConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.01},
    {"max_total_exposure_fraction": 1.2},
    {"source_hour_shift": 24},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Current user-selected XRP default allocates 95% at 1x.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(95000.0)
    assert notional >= 5.0 
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
