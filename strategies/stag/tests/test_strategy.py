"""Strategy tests (package had no tests before Strategy Refactor V3)."""


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.stag import strategy as _module
from strategies.stag.strategy import Stag as _Strategy
from strategies.stag.strategy import StagConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._position_quantity(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stag"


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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.95}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_roe_pct': 0.05}, {'stop_loss_roe_pct': 300.0}])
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
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping (see the order_fraction description in the manifest).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.75)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_roe_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.1, low=99.9, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg,
        instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_ENTRY = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_discovery_resolves_package():
    from algorover_backtest_core.discovery import resolve_strategy

    descriptor = resolve_strategy("stag", strategies_root=_Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is _Strategy and descriptor.config_cls is _Config


def test_trailing_lock_ladder():
    assert _module._trailing_lock_pct(10.0) is None or _module._trailing_lock_pct(10.0) >= 0
    assert _module._trailing_lock_pct(250.0) == 85.0
    assert _module._trailing_lock_pct(60.0) == 55.0


_BOUND = ('on_bar', '_manage_open_position', '_restore_entry_state', '_close_position', '_clear_entry_state',
          '_position_roe_pct', '_average_entry_price', '_latch_exit', '_has_pending', '_is_flat',
          '_is_signal_bar', '_is_daily_bar', '_append_bar', '_recently_signaled', '_can_enter')


def _stub(thesis=None, **kw):
    stub, calls, st = _base_stub(_BOUND, **kw)
    stub.portfolio.is_flat = lambda i: not (st["long"] or st["short"])
    stub.composite_bar_type = stub.daily_composite_bar_type = None
    stub.daily_bar_type = "DAILY"
    stub.clock = _NS(utc_now=lambda: __import__("datetime").datetime(2026, 1, 1))
    for name in ("_closes_4h", "_volumes_4h", "_lows_4h", "_highs_4h", "_daily_lows", "_daily_highs"):
        setattr(stub, name, [])
    stub._entry_price = stub._entry_side = stub._entry_ns = stub._last_signal_ns = stub._last_entry_ns = None
    stub._entry_leverage, stub._peak_roe_pct, stub._retrace_breach_count = 1.0, 0.0, 0
    stub._entries_today, stub._entry_day = 0, None
    stub.log = _NS(info=lambda *a: None)
    stub.thesis = thesis
    stub.config.trend_lookback = 10_000  # keep the trend-flip exit out of these unit paths
    stub._enter = lambda side, *a: calls.append(("enter", side))
    for position in st["positions"]:
        position.is_long = kw.get("long", False)
        position.ts_opened = 0
    return stub, calls, st


def _run(stub, close=100.0, ts=3_600_000_000_000):
    with _patch.object(_module, "build_thesis", lambda *a, **k: stub.thesis):
        stub.on_bar(_NS(bar_type="BT", close=_NS(as_double=lambda: close), low=_NS(as_double=lambda: close),
                        high=_NS(as_double=lambda: close), volume=_NS(as_double=lambda: 1.0), ts_event=ts))


def test_flat_thesis_enters_long():
    stub, calls, _ = _stub({"direction": "LONG"})
    _run(stub)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub({"direction": "LONG"}, pending=True)
    _run(stub)
    assert not _entries(calls)


def test_restart_rebuilds_roe_state_from_actual_fill():
    stub, calls, _ = _stub(None, long=True, avg=200.0)
    _run(stub, close=195.0)  # ROE -7.5% at 3x: inside the 25% ROE stop
    assert calls == [] and stub._entry_price == 200.0 and stub._entry_side == _Side.BUY
    assert stub._entry_leverage == 3.0


def test_restart_without_record_is_closed():
    stub, calls, _ = _stub(None, long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_roe_stop_latches_until_flat():
    stub, calls, state = _stub(None, long=True, avg=100.0)
    _run(stub, close=91.67)  # -24.99% ROE at 3x
    assert calls == []
    stub.thesis = {"direction": "LONG"}
    _run(stub, close=91.66)  # -25.02% ROE
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)
