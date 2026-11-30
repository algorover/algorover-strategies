import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.weekly_ema_regime_trail_long import WeeklyEmaRegimeTrailLong, WeeklyEmaRegimeTrailLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = WeeklyEmaRegimeTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = WeeklyEmaRegimeTrailLong(config)
        self.assertEqual(strategy.config.ema_length, 20)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.weekly_ema_regime_trail_long import strategy as _module
from strategies.weekly_ema_regime_trail_long.strategy import WeeklyEmaRegimeTrailLong as _Strategy
from strategies.weekly_ema_regime_trail_long.strategy import WeeklyEmaRegimeTrailLongConfig as _Config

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
    assert event["strategy_slug"] == "weekly-ema-regime-trail-long"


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
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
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
    assert profile["shorting_required"] is False
    # Source sizing mapping: notional_fraction 0.3 of balance at venue leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ():
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- behaviour on completed bars ----------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0, bar_type="BT"):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=bar_type, high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from collections import deque as _deque


def _stub(*, long=False, pending=False, prev_close=110.0, htf=100.0, atr=4.0, lows=(95.0,), highs=(101.0,)):
    calls = []
    live = {"long": long, "pending": pending}
    stub = _NS(
        id="S-1", signal_bar_type="BT", weekly_bar_type="WBT", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", atr_regime_mult=0.25, rsi_momentum_threshold=70.0,
                   use_rsi_filter=False, caution_range_atr_mult=1.5, caution_trail_atr_mult=0.2),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        _exit_pending=False, _htf_ema=htf, _prev_close=prev_close, _prev_bullish=False,
        _prev_caution=False, _trail_stop=None,
        _daily_ema=_NS(initialized=True), _atr=_NS(initialized=True, value=atr),
        _rsi=_NS(initialized=True, value=0.5),
        _lows=_deque(lows, maxlen=7), _highs=_deque(highs, maxlen=7),
        _warmup_daily=lambda bar: None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price=None: calls.append(("enter", side, price)),
    )
    stub._latch_exit = _MethodType(_Strategy._latch_exit, stub)
    return stub, calls, live


def test_bullish_regime_enters_long():
    stub, calls, _ = _stub()
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_does_not_add():
    stub, calls, _ = _stub(long=True, htf=80.0, prev_close=110.0)
    _Strategy.on_bar(stub, _mbar(low=99.0, close=100.0))
    assert not _entries(calls)
    assert stub._trail_stop == pytest.approx(91.0)


def test_trail_stop_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, htf=80.0)
    _Strategy.on_bar(stub, _mbar(low=91.5, close=91.01))
    assert calls == [] and stub._trail_stop == pytest.approx(91.0)
    _Strategy.on_bar(stub, _mbar(low=90.0, close=90.99))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["long"] = True
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())  # still long: keep closing, no trail/entry logic
    assert calls[-2:] == [("cancel",), ("close", True)] and stub._exit_pending


def test_weekly_ema_exit_uses_latch():
    stub, calls, _ = _stub(long=True, htf=99.5, lows=(80.0,))
    _Strategy.on_bar(stub, _mbar(low=98.0, close=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_recomputes_trail_from_recent_lows():
    stub, calls, _ = _stub(long=True, htf=50.0, lows=(195.0,), prev_close=200.0, atr=4.0)
    stub._trail_stop = None
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.0, close=190.5))
    assert calls == [("cancel",), ("close", True)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
