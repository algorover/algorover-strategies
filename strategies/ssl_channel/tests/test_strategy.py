from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ssl_channel.strategy import SslChannel
from strategies.ssl_channel.strategy import SslChannelConfig
from strategies.ssl_channel.strategy import ssl_levels, risk_exit


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        cfg = SslChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strat = SslChannel(cfg)
        self.assertIsNotNone(strat)

    def test_ssl_levels(self):
        hlv, up, down = ssl_levels(close=110, sma_high=100, sma_low=90, prev_hlv=0)
        self.assertEqual(hlv, 1)
        self.assertEqual((up, down), (100, 90))

    def test_risk_exit(self):
        self.assertTrue(risk_exit(close=90, entry=100, is_long=True, stop_distance=5, take_profit_distance=10))


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.ssl_channel import strategy as _module
from strategies.ssl_channel.strategy import SslChannel as _Strategy
from strategies.ssl_channel.strategy import SslChannelConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ssl-channel"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType as _BarType
    from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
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
    assert event["strategy_slug"] == _SLUG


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


@pytest.mark.parametrize("overrides", [{'atr_stop_mult': 0.005}, {'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}])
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('atr_stop_mult',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal ------------------------------------------------------

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False,
          qty=1.0, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: qty))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    for name in methods:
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


_METHODS = ("_average_entry", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
            "_has_pending", "on_bar")


def _mk(up_cross=0, **kw):
    """up_cross 1: SSL up crosses above down; -1: crosses below; 0: no cross."""
    attrs = dict(_hlv=0, _entry=0.0, _stop_distance=0.0, _tp_distance=0.0)
    attrs.update(kw)
    stub, calls, state = _stub(_METHODS, **attrs)
    ind = lambda v: _NS(initialized=True, value=v)
    stub.sma_high, stub.sma_low, stub.atr = ind(100.0), ind(100.0), ind(2.0)
    after = {1: (101.0, 99.0, 1), -1: (101.0, 99.0, -1), 0: (100.0, 100.0, 0)}[up_cross]

    def _update(bar):
        stub.sma_high.value, stub.sma_low.value, stub._hlv = after
    stub._update = _update
    return stub, calls, state


def test_flat_cross_enters():
    stub, calls, _ = _mk(1)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_reverse_cross_closes_first_and_opens_only_when_flat():
    stub, calls, state = _mk(1, short=True, avg=100.0)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0, 4.0, 3.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_atr_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _mk(0, long=True, avg=100.0, _stop_distance=4.0, _tp_distance=3.0)
    stub.on_bar(_vbar(close=96.01, low=90.0))
    assert calls == []
    stub.on_bar(_vbar(close=96.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._update = lambda bar: setattr(stub, "_hlv", 1) or setattr(stub.sma_high, "value", 101.0) or setattr(stub.sma_low, "value", 99.0)
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _mk(0, long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_and_current_atr():
    stub, calls, _ = _mk(0, short=True, avg=200.0)
    stub.on_bar(_vbar(close=203.9, high=210.0))
    assert calls == []
    stub.on_bar(_vbar(close=204.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _mk(1, pending=True)
    stub.on_bar(_vbar())
    assert calls == []
