import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.round_level_magnet_trail import RoundLevelMagnetTrail, RoundLevelMagnetTrailConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RoundLevelMagnetTrailConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = RoundLevelMagnetTrail(config)
        self.assertEqual(strategy.config.round_level_ticks, 500)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.round_level_magnet_trail import strategy as _module
from strategies.round_level_magnet_trail.strategy import RoundLevelMagnetTrail as _Strategy
from strategies.round_level_magnet_trail.strategy import RoundLevelMagnetTrailConfig as _Config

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
    assert event["strategy_slug"] == "round-level-magnet-trail"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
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


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


_BIND = ("on_bar", "_latch_exit", "_average_entry", "_trail_hit", "_has_pending", "_flip",
         "on_position_closed", "_is_flat", "_open", "_reset_trail")


def _rstub(level=100.0, **kw):
    stub, calls, state = _stub(bind=_BIND, _stop_price=0.0, _trail_peak=0.0, _trail_trough=0.0,
                               _prev_close=100.0, _round_level=level, _lows=[], _highs=[], **kw)
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.1), multiplier=1.0)
    stub._advance = lambda bar, track_extremes: None
    return stub, calls, state


def test_flat_long_signal_enters_and_starts_trail_from_bar_high():
    stub, calls, _ = _rstub()
    stub.on_bar(_vbar(high=100.8, low=100.2, close=100.5))
    assert calls == [("enter", _Side.BUY)]
    assert stub._trail_peak == 100.8 and stub._stop_price == pytest.approx(99.8)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _rstub(short=True)
    stub._stop_price, stub._trail_trough = 200.0, 99.9
    stub.on_bar(_vbar(high=100.8, low=100.2, close=100.5))
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls and stub._stop_price == 0.0
    stub._deferred_entry = (_Side.BUY, 100.5, 100.8, 100.2, 1.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY) and stub._stop_price == pytest.approx(99.8)


def test_trail_hit_latches_reduce_only_close_until_flat():
    stub, calls, state = _rstub(long=True)
    stub._stop_price, stub._trail_peak = 99.0, 100.0
    stub.on_bar(_vbar(high=100.0, low=98.95, close=100.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    stub.on_bar(_vbar(high=100.8, low=100.2, close=100.5))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar(high=100.8, low=100.2, close=100.5))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_trail_hit_closes():
    stub, calls, _ = _rstub(short=True, level=0.0)
    stub._stop_price, stub._trail_trough = 101.0, 100.0
    stub.on_bar(_vbar(high=101.0, low=100.5, close=100.8))
    assert calls == [("cancel",), ("close", True)]


def test_restart_restarts_trail_from_avg_px_open():
    stub, calls, _ = _rstub(long=True, avg=200.0, level=0.0)
    stub.on_bar(_vbar(high=199.5, low=199.05, close=199.2))
    assert calls == [] and stub._stop_price == pytest.approx(199.0)
    stub.on_bar(_vbar(high=199.5, low=199.0, close=199.2))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _rstub(long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _rstub(pending=True)
    stub.on_bar(_vbar(high=100.8, low=100.2, close=100.5))
    assert calls == []
