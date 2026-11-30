from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.sma_crossover_volume_dynamic_stops import SmaCrossoverVolumeDynamicStops
from strategies.sma_crossover_volume_dynamic_stops import SmaCrossoverVolumeDynamicStopsConfig
from strategies.sma_crossover_volume_dynamic_stops.strategy import SignalEngine


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


def create_engine(max_bars_in_trade: int = 50) -> SignalEngine:
    """Return a pure signal engine configured with explicit FMZ defaults."""
    return SignalEngine(
        fast_sma_period=7,
        slow_sma_period=25,
        volume_sma_period=20,
        stop_loss_pct=1.0,
        take_profit_pct=2.0,
        max_bars_in_trade=max_bars_in_trade,
    )


class SignalEngineTest(unittest.TestCase):
    def test_cross_above_requires_volume_above_current_sma(self) -> None:
        engine = create_engine()
        for _ in range(25):
            engine.update(101.0, 99.0, 100.0, 100.0)
        decision = engine.update(121.0, 119.0, 120.0, 200.0)
        self.assertEqual(decision.direction, "LONG")

        blocked = create_engine()
        for _ in range(25):
            blocked.update(101.0, 99.0, 100.0, 100.0)
        self.assertIsNone(blocked.update(121.0, 119.0, 120.0, 50.0).direction)

    def test_cross_below_requires_volume_below_current_sma(self) -> None:
        engine = create_engine()
        for _ in range(25):
            engine.update(101.0, 99.0, 100.0, 100.0)
        decision = engine.update(81.0, 79.0, 80.0, 50.0)
        self.assertEqual(decision.direction, "SHORT")

        blocked = create_engine()
        for _ in range(25):
            blocked.update(101.0, 99.0, 100.0, 100.0)
        self.assertIsNone(blocked.update(81.0, 79.0, 80.0, 200.0).direction)

    def test_percentage_exits_use_signal_close_reference(self) -> None:
        long_engine = create_engine()
        long_engine.record_entry("LONG", 100.0)
        self.assertEqual(long_engine.update(101.0, 99.0, 100.0, 100.0).exit_reason, "STOP_LOSS")

        short_engine = create_engine()
        short_engine.record_entry("SHORT", 100.0)
        self.assertEqual(short_engine.update(100.5, 98.0, 100.0, 100.0).exit_reason, "TAKE_PROFIT")

    def test_time_exit_occurs_after_configured_bar_count(self) -> None:
        engine = create_engine(max_bars_in_trade=3)
        engine.update(101.0, 99.0, 100.0, 100.0)
        engine.record_entry("LONG", 100.0)
        for _ in range(2):
            self.assertIsNone(engine.update(100.5, 99.5, 100.0, 100.0).exit_reason)
        self.assertEqual(engine.update(100.5, 99.5, 100.0, 100.0).exit_reason, "MAX_BARS")


class StrategyContractTest(unittest.TestCase):
    def test_explicit_source_defaults_are_preserved(self) -> None:
        config = SmaCrossoverVolumeDynamicStopsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_sma_period, 7)
        self.assertEqual(config.slow_sma_period, 25)
        self.assertEqual(config.volume_sma_period, 20)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertEqual(config.max_bars_in_trade, 50)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = SmaCrossoverVolumeDynamicStopsConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_sma_period=strategy["fast_sma_period"],
            slow_sma_period=strategy["slow_sma_period"],
            volume_sma_period=strategy["volume_sma_period"],
            stop_loss_pct=strategy["stop_loss_pct"],
            take_profit_pct=strategy["take_profit_pct"],
            max_bars_in_trade=strategy["max_bars_in_trade"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.fast_sma_period, config.slow_sma_period)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_sma_period)

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("sma_crossover_volume_dynamic_stops")
        self.assertIs(descriptor.strategy_cls, SmaCrossoverVolumeDynamicStops)
        self.assertIs(descriptor.config_cls, SmaCrossoverVolumeDynamicStopsConfig)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            SmaCrossoverVolumeDynamicStops(
                SmaCrossoverVolumeDynamicStopsConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_crossover_volume_dynamic_stops import strategy as _module
from strategies.sma_crossover_volume_dynamic_stops.strategy import SmaCrossoverVolumeDynamicStops as _Strategy
from strategies.sma_crossover_volume_dynamic_stops.strategy import SmaCrossoverVolumeDynamicStopsConfig as _Config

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
    assert event["strategy_slug"] == "sma-crossover-volume-dynamic-stops"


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
    {'order_fraction': 0.8},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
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


from strategies.sma_crossover_volume_dynamic_stops.strategy import SignalDecision as _Decision


def _s(direction=None, exit_reason=None, engine=None, entry_ref=100.0, **kw):
    stub, calls, live = _stub(**kw)
    stub.config.bar_type = "BT"
    stub.signals = _NS(position_direction=engine, entry_reference_price=entry_ref if engine else None)

    def record_entry(direction, price):
        stub.signals.position_direction, stub.signals.entry_reference_price = direction, price
        calls.append(("record", direction, price))

    def record_exit():
        stub.signals.position_direction = stub.signals.entry_reference_price = None

    stub.signals.record_entry, stub.signals.record_exit = record_entry, record_exit
    stub.decision = _Decision(direction, exit_reason)
    stub._update_signal = lambda bar: stub.decision
    stub._submit_entry = lambda d, p: calls.append(("enter", d))
    stub._ensure_protection = _MethodType(_Strategy._ensure_protection, stub)
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(direction="SHORT")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", "SHORT")]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(direction="LONG", engine="LONG", long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_source_exit_latches_reduce_only_close_until_flat():
    stub, calls, live = _s(exit_reason="STOP_LOSS", engine="LONG", long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub.signals.position_direction is None
    _flat(live)
    live["pending"] = True
    stub.decision = _Decision("LONG", None)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", "LONG")


def test_restart_reanchors_exits_to_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("record", "LONG", 200.0)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_engine_side_mismatch_is_reanchored():
    stub, calls, _ = _s(engine="LONG", short=True, avg=150.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("record", "SHORT", 150.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(direction="LONG", engine="SHORT", short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == ("LONG", 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = ("LONG", 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = ("LONG", 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", "LONG")


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(direction="LONG", pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_stale_engine_exit_while_flat_does_not_trade():
    stub, calls, _ = _s(direction="LONG", exit_reason="MAX_BARS", engine="LONG")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",)] and stub.signals.position_direction is None


def test_submit_entry_uses_managed_sizing_and_records_after_submission():
    submitted, recorded = [], []
    stub = _NS(config=_v3_config(), order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append,
               signals=_NS(record_entry=lambda d, p: recorded.append((d, p))))
    stub._qty = lambda price: None
    _Strategy._submit_entry(stub, "LONG", 100.0)
    assert not submitted and not recorded
    stub._qty = lambda price: 0.5
    _Strategy._submit_entry(stub, "SHORT", 100.0)
    assert submitted[0]["order_side"] == _Side.SELL and recorded == [("SHORT", 100.0)]


if __name__ == "__main__":
    unittest.main()
