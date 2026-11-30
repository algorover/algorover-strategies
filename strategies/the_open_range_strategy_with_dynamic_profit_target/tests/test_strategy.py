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

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.the_open_range_strategy_with_dynamic_profit_target import __all__
from strategies.the_open_range_strategy_with_dynamic_profit_target.strategy import OpenRangeDynamicProfitTargetStrategyConfig
from strategies.the_open_range_strategy_with_dynamic_profit_target.strategy import OpenRangeSignal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class OpenRangeSignalTest(unittest.TestCase):
    def _bar(
        self,
        signal: OpenRangeSignal,
        end: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ):
        return signal.update(end, open_price, high, low, close)

    def _seed_until_opening_range(self, signal: OpenRangeSignal, day: datetime) -> None:
        current = day
        while current < day.replace(hour=10):
            current += timedelta(minutes=15)
            self._bar(signal, current, 95.0, 99.0, 91.0, 95.0)

    def test_source_defaults_are_constructible(self) -> None:
        config = OpenRangeDynamicProfitTargetStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
            opening_range_minutes=30,
            ma_period=20,
            select_long=True,
            select_short=False,
        )
        self.assertEqual(config.opening_range_minutes, 30)
        self.assertEqual(config.ma_period, 20)
        self.assertTrue(config.select_long)
        self.assertFalse(config.select_short)

    def test_long_breakout_uses_first_thirty_minutes_and_hourly_close(self) -> None:
        signal = OpenRangeSignal()
        day = datetime(2026, 5, 19, tzinfo=timezone.utc)
        self._seed_until_opening_range(signal, day)
        for minute, close in ((15, 96.0), (30, 97.0), (45, 98.0)):
            self.assertIsNone(
                self._bar(
                    signal,
                    day.replace(hour=10, minute=minute),
                    95.0,
                    99.0,
                    94.0,
                    close,
                ),
            )
        decision = self._bar(
            signal,
            day.replace(hour=11),
            98.0,
            102.0,
            97.0,
            101.0,
        )
        self.assertIsNotNone(decision)
        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.enter_short)

    def test_default_short_selection_remains_disabled(self) -> None:
        signal = OpenRangeSignal()
        day = datetime(2026, 5, 19, tzinfo=timezone.utc)
        self._seed_until_opening_range(signal, day)
        for minute in (15, 30, 45):
            self._bar(
                signal,
                day.replace(hour=10, minute=minute),
                95.0,
                96.0,
                91.0,
                94.0,
            )
        decision = self._bar(
            signal,
            day.replace(hour=11),
            94.0,
            95.0,
            88.0,
            89.0,
        )
        self.assertIsNotNone(decision)
        self.assertFalse(decision.enter_short)

    def test_short_breakout_can_be_enabled_without_changing_direction(self) -> None:
        signal = OpenRangeSignal(select_short=True)
        day = datetime(2026, 5, 19, tzinfo=timezone.utc)
        self._seed_until_opening_range(signal, day)
        for minute in (15, 30, 45):
            self._bar(
                signal,
                day.replace(hour=10, minute=minute),
                95.0,
                96.0,
                91.0,
                94.0,
            )
        decision = self._bar(
            signal,
            day.replace(hour=11),
            94.0,
            95.0,
            88.0,
            89.0,
        )
        self.assertIsNotNone(decision)
        self.assertTrue(decision.enter_short)

    def test_rejects_unordered_or_non_base_bars(self) -> None:
        signal = OpenRangeSignal()
        now = datetime(2026, 5, 19, 0, 15, tzinfo=timezone.utc)
        self._bar(signal, now, 95.0, 100.0, 90.0, 96.0)
        with self.assertRaisesRegex(ValueError, "ordered"):
            self._bar(signal, now, 95.0, 100.0, 90.0, 96.0)
        with self.assertRaisesRegex(ValueError, "boundary"):
            self._bar(
                OpenRangeSignal(),
                now.replace(minute=16),
                95.0,
                100.0,
                90.0,
                96.0,
            )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.the_open_range_strategy_with_dynamic_profit_target as package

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
        OpenRangeDynamicProfitTargetStrategyConfig(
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
        resolved = resolve_strategy("the_open_range_strategy_with_dynamic_profit_target")
        self.assertEqual(
            resolved.strategy_cls.__name__,
            "OpenRangeDynamicProfitTargetStrategy",
        )
        self.assertEqual(
            resolved.config_cls.__name__,
            "OpenRangeDynamicProfitTargetStrategyConfig",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.the_open_range_strategy_with_dynamic_profit_target import strategy as _module
from strategies.the_open_range_strategy_with_dynamic_profit_target.strategy import OpenRangeDynamicProfitTargetStrategy as _Strategy
from strategies.the_open_range_strategy_with_dynamic_profit_target.strategy import OpenRangeDynamicProfitTargetStrategyConfig as _Config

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
    assert event["strategy_slug"] == "the-open-range-strategy-with-dynamic-profit-target"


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1 * 63924.6 / 100000)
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


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from strategies.the_open_range_strategy_with_dynamic_profit_target.strategy import OpenRangeDecision as _D

_LONG = _D(enter_long=True)
_SHORT = _D(enter_short=True)
_EXIT = _D(exit_long=True, exit_short=True)
_NONE = _D()


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_open"), **kw)
    stub.config.bar_type = "BT"
    stub.signal_value = signal
    stub._update_signal = lambda bar: stub.signal_value
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add_and_exit_closes():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []
    stub.signal_value = _EXIT
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=97.01))
    assert calls == []
    stub.signal_value = _LONG
    _Strategy.on_bar(stub, _mbar(high=100.5, low=97.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=102.99, low=99.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.0, low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=194.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=194.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
