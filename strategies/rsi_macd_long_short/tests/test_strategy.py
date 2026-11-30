from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_macd_long_short as strategy_package
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.rsi_macd_long_short.strategy import RsiMacdLongShortStrategyConfig
from strategies.rsi_macd_long_short.strategy import SourceMacd
from strategies.rsi_macd_long_short.strategy import source_signals
from strategies.rsi_macd_long_short.strategy import target_position


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


STRATEGY_NAME = "rsi_macd_long_short"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalTest(unittest.TestCase):
    def test_rsi_crosses_create_entries_in_source_direction(self) -> None:
        short_entry, _, long_entry, _ = source_signals(
            rsi=69.0,
            previous_rsi=71.0,
            macd_line=0.0,
            signal_line=0.0,
            previous_macd_line=0.0,
            previous_signal_line=0.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertTrue(short_entry)
        self.assertFalse(long_entry)

        short_entry, _, long_entry, _ = source_signals(
            rsi=31.0,
            previous_rsi=29.0,
            macd_line=0.0,
            signal_line=0.0,
            previous_macd_line=0.0,
            previous_signal_line=0.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertFalse(short_entry)
        self.assertTrue(long_entry)

    def test_macd_crosses_exit_only_the_matching_side(self) -> None:
        signals = source_signals(
            rsi=50.0,
            previous_rsi=50.0,
            macd_line=1.0,
            signal_line=0.5,
            previous_macd_line=-0.5,
            previous_signal_line=0.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (False, True, False, False))
        self.assertEqual(
            target_position(
                -1,
                short_entry=signals[0],
                short_exit=signals[1],
                long_entry=signals[2],
                long_exit=signals[3],
            ),
            0,
        )
        self.assertEqual(
            target_position(
                1,
                short_entry=signals[0],
                short_exit=signals[1],
                long_entry=signals[2],
                long_exit=signals[3],
            ),
            1,
        )

    def test_entry_reverses_an_opposite_position(self) -> None:
        self.assertEqual(
            target_position(
                1,
                short_entry=True,
                short_exit=False,
                long_entry=False,
                long_exit=False,
            ),
            -1,
        )
        self.assertEqual(
            target_position(
                -1,
                short_entry=False,
                short_exit=False,
                long_entry=True,
                long_exit=False,
            ),
            1,
        )

    def test_macd_uses_pine_style_ema_seeding(self) -> None:
        macd = SourceMacd(2, 3, 2)
        self.assertEqual(macd.update(10.0), (0.0, 0.0))
        macd_line, signal_line = macd.update(13.0)
        self.assertAlmostEqual(macd_line, 0.5)
        self.assertAlmostEqual(signal_line, 1.0 / 3.0)


class ConfigurationTest(unittest.TestCase):
    def test_fmz_defaults_are_constructible_explicitly(self) -> None:
        config = RsiMacdLongShortStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            warmup_days=3,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.macd_fast_length, 12)
        self.assertEqual(config.macd_slow_length, 26)
        self.assertEqual(config.macd_signal_length, 9)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["macd_fast_length"], strategy["macd_slow_length"])
        self.assertLess(strategy["rsi_oversold"], strategy["rsi_overbought"])
        self.assertGreater(strategy["order_fraction"], 0.0)
        self.assertGreater(strategy["warmup_days"], 0)


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        config_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, StrategyConfig)
        ]
        strategy_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, Strategy)
        ]
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)
        self.assertEqual(
            set(strategy_package.__all__),
            {"RsiMacdLongShortStrategy", "RsiMacdLongShortStrategyConfig"},
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(STRATEGY_NAME)
        self.assertIs(resolved.strategy_cls, strategy_package.RsiMacdLongShortStrategy)
        self.assertIs(
            resolved.config_cls,
            strategy_package.RsiMacdLongShortStrategyConfig,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_macd_long_short import strategy as _module
from strategies.rsi_macd_long_short.strategy import RsiMacdLongShortStrategy as _Strategy
from strategies.rsi_macd_long_short.strategy import RsiMacdLongShortStrategyConfig as _Config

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
    assert event["strategy_slug"] == "rsi-macd-long-short"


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
    {'order_fraction': 0.1},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639246)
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


# --- V3 behaviour: risk exit, latch, restart, reversal -----------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=100.2, low=99.8, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], "instrument_id": _INSTR, "bar_type": "BT",}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        unused=lambda *a: (lambda s: None)(live["signal"]),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
        _previous_rsi=50.0, _previous_macd_line=0.0, _previous_signal_line=0.0,
        rsi=_NS(initialized=True, value=0.5, update_raw=lambda v: None),
        macd=_NS(update=lambda close: (0.0, 0.0)),
    )
    stub._live_signal = lambda: live["signal"]
    for name in ('_current_position', '_move_to_target', '_stop_hit', '_entry_price', '_latch_exit', '_is_flat',):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar=None):
    bar = bar or _mbar()
    s = stub._live_signal()
    # (short_entry, short_exit, long_entry, long_exit)
    with _patch.object(_module, "source_signals", return_value=(s == -1, False, s == 1, False)):
        _Strategy._process_bar(stub, bar, allow_orders=True)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal=1)
    _run(stub)
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=1)
    _run(stub)
    assert _entries(calls) == [] and ("close", True) not in calls


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _run(stub, _mbar(low=95.01))
    assert calls == []
    live["signal"] = 1
    _run(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, _mbar(high=201.0, low=190.5, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=201.0, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=1)
    _run(stub)
    assert calls == []


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _stub(short=True)
    _run(stub, _mbar(high=104.99))
    assert calls == []
    _run(stub, _mbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=1)
    _run(stub)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # flat, order pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("enter", _Side.BUY)


def test_macd_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    with _patch.object(_module, "source_signals", return_value=(False, False, False, True)):
        _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("close", True)]


if __name__ == "__main__":
    unittest.main()
