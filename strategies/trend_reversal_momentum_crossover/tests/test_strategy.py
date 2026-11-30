from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.trend_reversal_momentum_crossover as strategy_package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.trend_reversal_momentum_crossover.strategy import SourceAdx
from strategies.trend_reversal_momentum_crossover.strategy import SourcePivots
from strategies.trend_reversal_momentum_crossover.strategy import TrendReversalMomentumCrossoverStrategyConfig
from strategies.trend_reversal_momentum_crossover.strategy import configured_entry_side
from strategies.trend_reversal_momentum_crossover.strategy import exit_decision
from strategies.trend_reversal_momentum_crossover.strategy import source_signal


class SourceSignalTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = TrendReversalMomentumCrossoverStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            inverse_strategy=False,
            direction="Both",
            left_bars=6,
            right_bars=6,
            macd_fast=12,
            macd_slow=26,
            macd_signal=7,
            sell_qty_pct=50.0,
            adx_length=14,
            long_take_profit_1_pct=6.0,
            long_take_profit_2_pct=12.0,
            long_stop_loss_pct=3.0,
            short_take_profit_1_pct=6.0,
            short_take_profit_2_pct=12.0,
            short_stop_loss_pct=3.0,
            order_fraction=0.0639393,
            warmup_days=3,
            trade_start_ns=1,
        )
        self.assertEqual(config.macd_fast, 12)
        self.assertEqual(config.sell_qty_pct, 50.0)
        self.assertFalse(config.inverse_strategy)

    def test_signal_preserves_strict_long_and_short_conditions(self) -> None:
        common = {
            "close": 111.0,
            "resistance": 110.0,
            "support": 90.0,
            "rsi": 51.0,
            "plus_di": 25.0,
            "minus_di": 15.0,
            "adx": 20.01,
        }
        self.assertEqual(
            source_signal(
                previous_macd=-1.0,
                macd=1.0,
                previous_signal=0.0,
                signal=0.0,
                **common,
            ),
            1,
        )
        self.assertEqual(
            source_signal(
                previous_macd=1.0,
                macd=-1.0,
                previous_signal=0.0,
                signal=0.0,
                close=89.0,
                resistance=110.0,
                support=90.0,
                rsi=49.0,
                plus_di=15.0,
                minus_di=25.0,
                adx=20.01,
            ),
            -1,
        )

    def test_inverse_and_direction_preserve_source_ordering(self) -> None:
        self.assertEqual(configured_entry_side(1, inverse_strategy=True, direction="Both"), -1)
        self.assertEqual(configured_entry_side(-1, inverse_strategy=True, direction="Long"), 1)
        self.assertEqual(configured_entry_side(1, inverse_strategy=False, direction="Short"), 0)


class SourceIndicatorTest(unittest.TestCase):
    def test_pivot_is_available_only_after_right_bars(self) -> None:
        pivots = SourcePivots(left_bars=2, right_bars=2)
        for high in (1.0, 2.0, 5.0, 3.0):
            pivots.update(high, 0.0)
            self.assertIsNone(pivots.resistance)
        pivots.update(2.0, 0.0)
        self.assertEqual(pivots.resistance, 5.0)

    def test_adx_uses_fourteen_dx_values_after_directional_warmup(self) -> None:
        adx = SourceAdx(period=14)
        for index in range(27):
            price = 100.0 + index
            adx.update(price + 1.0, price - 1.0, price)
            self.assertIsNone(adx.value)
        adx.update(128.0, 126.0, 127.0)
        self.assertAlmostEqual(adx.value or 0.0, 100.0)


class ExitLifecycleTest(unittest.TestCase):
    def test_long_first_target_moves_remaining_stop_to_break_even(self) -> None:
        first = exit_decision(
            side=1,
            entry_price=100.0,
            high=106.0,
            low=99.0,
            first_target_taken=False,
            take_profit_1_pct=6.0,
            take_profit_2_pct=12.0,
            stop_loss_pct=3.0,
        )
        self.assertEqual(first, "target_1")
        second = exit_decision(
            side=1,
            entry_price=100.0,
            high=110.0,
            low=100.0,
            first_target_taken=True,
            take_profit_1_pct=6.0,
            take_profit_2_pct=12.0,
            stop_loss_pct=3.0,
        )
        self.assertEqual(second, "stop")

    def test_short_stop_and_second_target_are_symmetric(self) -> None:
        self.assertEqual(
            exit_decision(
                side=-1,
                entry_price=100.0,
                high=99.0,
                low=88.0,
                first_target_taken=True,
                take_profit_1_pct=6.0,
                take_profit_2_pct=12.0,
                stop_loss_pct=3.0,
            ),
            "target_2",
        )


class PackageTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = TrendReversalMomentumCrossoverStrategyConfig(**payload["strategy"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLess(config.macd_fast, config.macd_slow)
        self.assertLess(config.long_take_profit_1_pct, config.long_take_profit_2_pct)
        self.assertLess(config.short_take_profit_1_pct, config.short_take_profit_2_pct)
        self.assertLessEqual(config.sell_qty_pct, 100.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "trend_reversal_momentum_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.config_cls, TrendReversalMomentumCrossoverStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trend_reversal_momentum_crossover import strategy as _module
from strategies.trend_reversal_momentum_crossover.strategy import TrendReversalMomentumCrossoverStrategy as _Strategy
from strategies.trend_reversal_momentum_crossover.strategy import TrendReversalMomentumCrossoverStrategyConfig as _Config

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
    assert event["strategy_slug"] == "trend-reversal-momentum-crossover"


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
    {"order_fraction": 0.05, "max_total_exposure_fraction": 0.04},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"long_stop_loss_pct": 0.05},
    {"short_stop_loss_pct": 100.0},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(63939.3 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["long_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, restart, reversal and latch behaviour ------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["long_stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], **extra}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *a: calls.append(("enter", side)),
        unsubscribe_bars=lambda bt: calls.append(("unsubscribe",)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert ("cancel",) in calls and ("close", True) in calls


def test_deferred_entry_opens_only_when_flat_without_pending():
    stub, calls, live = _stub(short=True)
    stub._enter = lambda side, *a: calls.append(("enter", side))
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still open in cache -> no entry
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # flat but pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    stub._exit_pending = True
    _Strategy.on_position_closed(stub, _closed())  # exit latch active -> no entry
    assert not _entries(calls)
    stub._exit_pending = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_latch_keeps_closing_until_flat_and_idle():
    stub, calls, live = _stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending
    live["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and not stub._exit_pending


def _source_stub(**kw):
    stub, calls, live = _stub(**kw)
    stub.fast_ema = _NS(update=lambda v: 1.0)
    stub.slow_ema = _NS(update=lambda v: 0.0)
    stub.signal_ema = _NS(update=lambda v: 0.5)
    stub.rsi = _NS(update=lambda c: None, value=60.0)
    stub.adx = _NS(update=lambda h, l, c: None, value=30.0, plus_di=30.0, minus_di=10.0)
    stub.pivots = _NS(update=lambda h, l: None, resistance=90.0, support=80.0)
    stub._previous_macd = stub._previous_signal = 0.0
    stub._tracked_side, stub._entry_price, stub._first_target_taken = 0, None, False
    stub.cache.positions_open = lambda **k: live["positions"]
    for name in ("_current_side", "_position_average_price", "_open_positions", "_try_entry",
                 "_manage_exit", "_open_quantity"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._submit_market = lambda side, qty, reduce_only: calls.append(("partial", side, qty, reduce_only))
    return stub, calls, live


def test_flat_signal_enters_through_managed_sizing():
    stub, calls, live = _source_stub()
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, live = _source_stub(pending=True)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == []


def test_open_position_blocks_new_entry():
    stub, calls, live = _source_stub(long=True, avg=100.0)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not _entries(calls) and stub._entry_price == 100.0


def test_source_stop_from_actual_fill_latches_reduce_only():
    stub, calls, live = _source_stub(long=True, avg=200.0)
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 * (1 - _PCT / 100) + 0.01, close=199.0),
                           allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 * (1 - _PCT / 100), close=199.0),
                           allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not _entries(calls) and stub._exit_pending
    live["pending"] = False
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not stub._exit_pending


def test_first_target_is_reduce_only_partial():
    stub, calls, live = _source_stub(long=True, avg=100.0)
    _Strategy._process_bar(stub, _mbar(high=106.0, low=100.0, close=105.0), allow_orders=True)
    assert calls == [("partial", -1, 0.5, True)] and stub._first_target_taken


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, live = _source_stub(short=True, avg=100.0)
    _Strategy._process_bar(stub, _mbar(high=103.0, low=99.0, close=101.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_record_closes():
    stub, calls, live = _source_stub(long=True, record=False)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
