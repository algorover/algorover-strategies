import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_breakout_tracking import VwapBreakoutTracking
from strategies.vwap_breakout_tracking import VwapBreakoutTrackingConfig
from strategies.vwap_breakout_tracking.strategy import _SessionVwap
from strategies.vwap_breakout_tracking.strategy import _SignalTracker


class VwapBreakoutTrackingTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = VwapBreakoutTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            warmup_days=1,
        )
        strategy = VwapBreakoutTracking(config)
        self.assertEqual(strategy.config.order_fraction, 0.75)
        self.assertEqual(strategy.config.warmup_days, 1)

    def test_session_vwap_uses_close_and_resets_each_day(self):
        vwap = _SessionVwap()
        vwap.update("2026-08-16", close=100.0, volume=2.0)
        vwap.update("2026-08-16", close=110.0, volume=1.0)
        self.assertAlmostEqual(vwap.value, 310.0 / 3.0)
        vwap.update("2026-08-17", close=90.0, volume=4.0)
        self.assertEqual(vwap.value, 90.0)

    def test_long_level_persists_until_later_crossover(self):
        tracker = _SignalTracker()
        closes = (95.0, 101.0, 102.0, 103.0, 104.0)
        for close in closes:
            result = tracker.update(high=close + 1.0, low=close - 1.0, close=close, vwap=100.0)
        self.assertFalse(result.enter_long)
        result = tracker.update(high=106.0, low=103.0, close=105.5, vwap=101.0)
        self.assertTrue(result.enter_long)
        self.assertFalse(result.enter_short)

    def test_short_level_and_vwap_exit_preserve_direction(self):
        tracker = _SignalTracker()
        closes = (105.0, 99.0, 98.0, 97.0, 96.0)
        for close in closes:
            result = tracker.update(high=close + 1.0, low=close - 1.0, close=close, vwap=100.0)
        self.assertFalse(result.enter_short)
        result = tracker.update(high=96.0, low=94.0, close=94.5, vwap=99.0)
        self.assertTrue(result.enter_short)
        result = tracker.update(high=101.0, low=98.0, close=100.0, vwap=99.5)
        self.assertTrue(result.exit_short)
        self.assertFalse(result.exit_long)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = VwapBreakoutTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            warmup_days=strategy_data["warmup_days"],
            order_fraction=strategy_data["order_fraction"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.order_fraction, 0.0)
        self.assertGreaterEqual(config.warmup_days * 24 * 12, 5)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("vwap_breakout_tracking", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, VwapBreakoutTracking)
        self.assertIs(descriptor.config_cls, VwapBreakoutTrackingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_breakout_tracking import strategy as _module
from strategies.vwap_breakout_tracking.strategy import VwapBreakoutTracking as _Strategy
from strategies.vwap_breakout_tracking.strategy import VwapBreakoutTrackingConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "vwap-breakout-tracking"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: percent-of-equity position_size_pct 75 at venue leverage 1
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000.0 * 0.75)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "stop_orders": [],
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: ([1] if live["pending"] else []) + live["stop_orders"],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_SHORT = {"long": False, "short": True, "exit_long": False, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(**kw)
    stub.signal = signal
    stub._signals = lambda *a, **k: stub.signal
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert not _entries(calls)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    pct = _v3_config().stop_loss_pct
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct + 0.01, close=100.0))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + pct - 0.01, low=99.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + pct, low=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct + 0.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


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


def test_vwap_exit_bar_opens_nothing_even_with_entry_signal():
    sig = {"long": False, "short": True, "exit_long": True, "exit_short": False, "exit_blocks_entry": True}
    stub, calls, _ = _s(signal=sig, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
