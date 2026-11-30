"""Focused tests for the FMZ 458267 migration."""
from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.morning_candle_breakout_reversion import __all__
from strategies.morning_candle_breakout_reversion.strategy import MorningCandleBreakoutReversionConfig
from strategies.morning_candle_breakout_reversion.strategy import MorningCandleSignal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class MorningCandleSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.signal = MorningCandleSignal()
        self.start = datetime(2026, 5, 16, 10, tzinfo=timezone.utc)

    def _set_morning_range(self) -> None:
        self.signal.update(self.start, 100.0, 90.0, 95.0)
        self.signal.update(self.start + timedelta(hours=1), 110.0, 100.0, 105.0)

    def test_source_defaults_are_constructible(self) -> None:
        config = MorningCandleBreakoutReversionConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            morning_hour=11,
            morning_minute=0,
            exit_hour=15,
            exit_minute=15,
            warmup_days=1,
            trade_start_ns=1,
        )
        self.assertEqual(config.morning_hour, 11)
        self.assertEqual(config.exit_minute, 15)

    def test_two_closes_above_morning_high_enter_long(self) -> None:
        self._set_morning_range()
        first = self.signal.update(self.start + timedelta(hours=2), 112.0, 106.0, 111.0)
        second = self.signal.update(self.start + timedelta(hours=3), 114.0, 109.0, 113.0)
        self.assertIsNone(first.entry_direction)
        self.assertEqual(second.entry_direction, "LONG")

    def test_two_closes_below_morning_low_reverse_short(self) -> None:
        self._set_morning_range()
        self.signal.update(self.start + timedelta(hours=2), 112.0, 106.0, 111.0)
        self.signal.update(self.start + timedelta(hours=3), 114.0, 109.0, 113.0)
        first = self.signal.update(self.start + timedelta(hours=4), 108.0, 95.0, 99.0)
        second = self.signal.update(self.start + timedelta(hours=5), 99.0, 88.0, 89.0)
        third = self.signal.update(self.start + timedelta(hours=6), 89.0, 85.0, 87.0)
        self.assertIsNone(first.entry_direction)
        self.assertEqual(second.entry_direction, "SHORT")
        self.assertIsNone(third.entry_direction)

    def test_range_boundary_closes_matching_direction(self) -> None:
        self._set_morning_range()
        self.signal.update(self.start + timedelta(hours=2), 112.0, 106.0, 111.0)
        self.signal.update(self.start + timedelta(hours=3), 114.0, 109.0, 113.0)
        decision = self.signal.update(self.start + timedelta(hours=4), 108.0, 99.0, 104.0)
        self.assertTrue(decision.close_position)

    def test_exact_exit_time_blocks_entries_until_next_morning(self) -> None:
        signal = MorningCandleSignal()
        signal.update(datetime(2026, 5, 16, 11, tzinfo=timezone.utc), 110.0, 100.0, 105.0)
        exit_decision = signal.update(
            datetime(2026, 5, 16, 15, 15, tzinfo=timezone.utc),
            109.0,
            101.0,
            106.0,
        )
        blocked = signal.update(
            datetime(2026, 5, 16, 16, 15, tzinfo=timezone.utc),
            115.0,
            105.0,
            114.0,
        )
        signal.update(datetime(2026, 5, 17, 11, tzinfo=timezone.utc), 120.0, 110.0, 115.0)
        self.assertTrue(exit_decision.close_position)
        self.assertIsNone(blocked.entry_direction)
        self.assertFalse(signal.no_new_trades)

    def test_one_hour_bars_cannot_match_1515_exit(self) -> None:
        signal = MorningCandleSignal()
        for hour in range(24):
            decision = signal.update(
                datetime(2026, 5, 16, hour, tzinfo=timezone.utc),
                101.0,
                99.0,
                100.0,
            )
            self.assertFalse(decision.close_position)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.morning_candle_breakout_reversion as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        MorningCandleBreakoutReversionConfig(**defaults["strategy"])
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("morning_candle_breakout_reversion")
        self.assertEqual(resolved.strategy_cls.__name__, "MorningCandleBreakoutReversionStrategy")
        self.assertEqual(resolved.config_cls.__name__, "MorningCandleBreakoutReversionConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.morning_candle_breakout_reversion import strategy as _module
from strategies.morning_candle_breakout_reversion.strategy import MorningCandleBreakoutReversionStrategy as _Strategy
from strategies.morning_candle_breakout_reversion.strategy import MorningCandleBreakoutReversionConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "morning-candle-breakout-reversion"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.001},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    decision = _NS(entry_direction={1: "LONG", -1: "SHORT", 0: None}[direction], close_position=False)
    stub.signal = _NS(update=lambda *a: decision)
    _MethodType(_Strategy._process_bar, stub)(bar or _vbar(), allow_orders=True)


def test_flat_signal_enters():
    stub, calls, _ = _flip_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []



def test_range_exit_closes_reduce_only_without_entry():
    stub, calls, _ = _flip_stub(long=True)
    stub.signal = _NS(update=lambda *a: _NS(entry_direction=None, close_position=True))
    _MethodType(_Strategy._process_bar, stub)(_vbar(), allow_orders=True)
    assert calls == [("close", True)]


def test_order_fraction_maps_fixed_quantity_at_median_price():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(61.133)
