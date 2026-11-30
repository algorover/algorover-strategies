from __future__ import annotations

import unittest

from strategies.three_ema.strategy import ema_area_signal


class ThreeEmaRulesTest(unittest.TestCase):
    def test_long_area_requires_ordered_emas_rising_mid_and_pullback(self) -> None:
        self.assertEqual(
            ema_area_signal(
                104.0,
                short_ema=105.0,
                mid_ema=103.0,
                long_ema=100.0,
                previous_mid_emas=(102.0, 101.0),
            ),
            "LONG",
        )

    def test_short_area_requires_ordered_emas_falling_mid_and_pullback(self) -> None:
        self.assertEqual(
            ema_area_signal(
                96.0,
                short_ema=95.0,
                mid_ema=97.0,
                long_ema=100.0,
                previous_mid_emas=(98.0, 99.0),
            ),
            "SHORT",
        )

    def test_signal_rejects_wrong_slope_or_price_boundary(self) -> None:
        self.assertIsNone(
            ema_area_signal(
                104.0,
                short_ema=105.0,
                mid_ema=103.0,
                long_ema=100.0,
                previous_mid_emas=(104.0, 102.0),
            )
        )
        self.assertIsNone(
            ema_area_signal(
                105.1,
                short_ema=105.0,
                mid_ema=103.0,
                long_ema=100.0,
                previous_mid_emas=(102.0, 101.0),
            )
        )

    def test_equal_ema_values_do_not_form_a_trend_area(self) -> None:
        self.assertIsNone(
            ema_area_signal(
                100.0,
                short_ema=101.0,
                mid_ema=100.0,
                long_ema=100.0,
                previous_mid_emas=(99.0, 98.0),
            )
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_ema import strategy as _module
from strategies.three_ema.strategy import ThreeEma as _Strategy
from strategies.three_ema.strategy import ThreeEmaConfig as _Config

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
    assert event["strategy_slug"] == "three-ema"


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
    # Source sizing mapping: fixed 1 BTC x BTCUSDT 1d median 63924.6 (2026-05-31..2026-08-29) = 63924.6 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 10 * 0.0639246)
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


# --- reversal, stop, restart and latch behaviour -----------------------------------

from collections import deque as _deque

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    ema = lambda: _NS(update_raw=lambda v: None, initialized=True, value=1.0)
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        short_ema=ema(), mid_ema=ema(), long_ema=ema(), mid_history=_deque([1.0, 1.0], maxlen=3),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=lambda signal, price: calls.append(("open", signal, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat", "_enter"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, live, bar):
    with _patch.object(_module, "ema_area_signal", return_value=live["signal"]):
        _Strategy._process_bar(stub, bar, allow_orders=True)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_signal_opens_through_sizing_path():
    stub, calls, live = _stub(signal="LONG")
    _run(stub, live, _mbar())
    assert _opens(calls) == [("open", "LONG", 100.0)]


def test_same_side_signal_does_not_add():
    stub, calls, live = _stub(long=True, signal="LONG")
    _run(stub, live, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal="LONG")
    _run(stub, live, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == ("LONG", 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _opens(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = ("LONG", 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # pending order -> no entry
    assert not _opens(calls)
    live["pending"] = False
    stub._deferred_entry = ("LONG", 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", "LONG", 100.0)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _run(stub, live, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    live["signal"] = "SHORT"
    _run(stub, live, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, live, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    live["signal"] = None
    _run(stub, live, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_short_stop_at_exact_boundary():
    stub, calls, live = _stub(short=True)
    _run(stub, live, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _run(stub, live, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, live = _stub(long=True, avg=200.0)
    _run(stub, live, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _run(stub, live, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, live = _stub(long=True, record=False)
    _run(stub, live, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, live = _stub(pending=True, signal="LONG")
    _run(stub, live, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
