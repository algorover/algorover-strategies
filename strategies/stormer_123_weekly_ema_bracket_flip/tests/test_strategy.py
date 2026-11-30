import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.stormer_123_weekly_ema_bracket_flip import (
    Stormer123WeeklyEmaBracketFlip,
    Stormer123WeeklyEmaBracketFlipConfig,
)


def _daily_bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Stormer123WeeklyEmaBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Stormer123WeeklyEmaBracketFlip(config)
        self.assertTrue(strategy.config.inside_bar_only)

    def test_advance_synthetic_bars(self):
        config = Stormer123WeeklyEmaBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Stormer123WeeklyEmaBracketFlip(config)
        for i in range(90):
            strategy._update_weekly_ema(100.0 + i)
        for i in range(10):
            strategy._advance(
                _daily_bar(110.0 + i, 95.0 + i, 105.0 + i, 1_000_000_000 + i),
                trade=False,
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.stormer_123_weekly_ema_bracket_flip import strategy as _module
from strategies.stormer_123_weekly_ema_bracket_flip.strategy import Stormer123WeeklyEmaBracketFlip as _Strategy
from strategies.stormer_123_weekly_ema_bracket_flip.strategy import Stormer123WeeklyEmaBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "stormer-123-weekly-ema-bracket-flip"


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
    {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- stop entries, bracket exit, reversal, restart and latch behaviour ---------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, short=False, pending=False, signal=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", signal_bar_type="BT", trend_bar_type="WT", instrument=object(),
        config=_NS(instrument_id=_INSTR, entry_cancel_bars=3, allow_long=True, allow_short=True),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: [object()] if live["long"] or live["short"] else []),
        _exit_pending=False, _deferred_entry=None,
        _pending_long_stop=None, _pending_short_stop=None,
        _long_stop=0.0, _long_tp=0.0, _short_stop=0.0, _short_tp=0.0,
        _bars_since_long=999, _bars_since_short=999,
        _advance=lambda bar, **kw: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_clear_long", "_clear_short", "_open_or_reverse"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _long_signal():
    return {"long": True, "short": False, "long_stop": 102.0, "long_sl": 95.0, "long_tp": 110.0,
            "short_stop": 98.0, "short_sl": 105.0, "short_tp": 90.0}


def test_long_signal_arms_stop_then_triggers_one_entry():
    stub, calls, live = _stub(signal=_long_signal())
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert calls == [] and stub._pending_long_stop == 102.0
    live["signal"] = None
    _Strategy.on_bar(stub, _mbar(high=102.0))
    assert calls == [("enter", _Side.BUY, 100.0)] and stub._pending_long_stop is None
    assert stub._long_stop == 95.0 and stub._long_tp == 110.0


def test_trigger_against_short_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True)
    stub._short_stop, stub._short_tp = 120.0, 80.0
    stub._pending_long_stop, stub._bars_since_long = 102.0, 0
    stub._long_stop, stub._long_tp = 95.0, 110.0
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    assert stub._short_stop == 0.0
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short
    assert not [c for c in calls if c[0] == "enter"]
    live.update(short=False, pending=True)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_long_bracket_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True)
    stub._long_stop, stub._long_tp = 95.0, 110.0
    _Strategy.on_bar(stub, _mbar(low=95.01, high=109.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._long_stop == 0.0
    live.update(long=False, pending=True)
    stub._pending_long_stop, stub._bars_since_long = 102.0, 0
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_short_bracket_target_closes():
    stub, calls, _ = _stub(short=True)
    stub._short_stop, stub._short_tp = 105.0, 90.0
    _Strategy.on_bar(stub, _mbar(high=104.99, low=90.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=90.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_bracket_state_is_closed():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_trigger():
    stub, calls, _ = _stub(pending=True)
    stub._pending_long_stop, stub._bars_since_long = 102.0, 0
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert calls == []


def test_both_triggers_on_one_bar_submit_only_one_entry():
    stub, calls, _ = _stub()
    stub._pending_long_stop, stub._bars_since_long = 102.0, 0
    stub._pending_short_stop, stub._bars_since_short = 98.0, 0
    _Strategy.on_bar(stub, _mbar(high=103.0, low=97.0))
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls[:2] == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()
