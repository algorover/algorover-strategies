from datetime import datetime, timezone

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.raccoon import Raccoon, RaccoonConfig
from strategies.raccoon.scoring import in_weekend_window
from strategies.raccoon.strategy import _trailing_lock_pct


def test_config_constructs_with_source_defaults():
    config = RaccoonConfig(
        instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
    )
    strategy = Raccoon(config)
    assert strategy.config.roe_leverage == 3.0
    assert strategy.config.stop_loss_roe_pct == 12.0


def test_weekend_window_and_trailing_ladder():
    assert in_weekend_window(datetime(2026, 8, 29, 12, tzinfo=timezone.utc))  # Saturday
    assert not in_weekend_window(datetime(2026, 8, 26, 12, tzinfo=timezone.utc))  # Wednesday
    assert _trailing_lock_pct(4.9) is None
    assert _trailing_lock_pct(5.0) == 30.0
    assert _trailing_lock_pct(60.0) == 85.0


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.raccoon import strategy as _module
from strategies.raccoon.strategy import Raccoon as _Strategy
from strategies.raccoon.strategy import RaccoonConfig as _Config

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
    assert event["strategy_slug"] == "raccoon"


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
    {'order_fraction': 0.6},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_roe_pct': 0.05},
    {'roe_leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.45)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_roe_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_research_preset_matches_default_strategy_block():
    assert _v3_preset("research")["strategy"] == _v3_preset()["strategy"]


# --- ROE stop, latch and restart -----------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"
_HOUR = 3_600_000_000_000


def _rstub(*, long=False, short=False, avg=100.0, record=True, pending=False, opened=0):
    calls = []
    state = {"flat": not (long or short), "pending": pending,
             "positions": [_NS(avg_px_open=avg, is_long=long, ts_opened=opened)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), log=_NS(info=lambda *a: None),
        portfolio=_NS(is_flat=lambda i: state["flat"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _entry_price=None, _entry_side=None, _entry_leverage=1.0, _entry_ns=None,
        _peak_roe_pct=0.0, _last_signal_ns=None, _last_entry_ns=None, _entries_today=0, _entry_day=None,
        _signal_closes=[100.0] * 30, _signal_volumes=[], _trend_lows=[], _trend_highs=[],
        _daily_lows=[], _daily_highs=[],
    )
    stub._enter = lambda side, price, ts: (calls.append(("enter", side)), True)[1]
    stub._is_trend_bar = stub._is_daily_bar = lambda bar: False
    stub._is_signal_bar = lambda bar: True
    stub._append_bar = lambda bar: None
    for name in ("on_bar", "_manage_open_position", "_rebuild_entry_state", "_latch_exit", "_has_pending",
                 "_position_roe_pct", "_average_entry_price", "_close_position", "_clear_entry_state",
                 "_recently_signaled", "_can_enter", "_bar_datetime"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(close=100.0, ts=0):
    return _NS(close=_NS(as_double=lambda: close), ts_event=ts)


def _run(stub, thesis=None, bar=None):
    with _patch.object(_module, "build_thesis", return_value=thesis):
        stub.on_bar(bar or _vbar())


def _arm_long(stub, entry=100.0):
    stub._entry_price, stub._entry_side, stub._entry_leverage, stub._entry_ns = entry, _Side.BUY, 3.0, 0


def test_flat_thesis_enters():
    stub, calls, _ = _rstub()
    _run(stub, {"direction": "LONG"})
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _rstub(pending=True)
    _run(stub, {"direction": "LONG"})
    assert calls == []


def test_open_position_does_not_add():
    stub, calls, _ = _rstub(long=True)
    _arm_long(stub)
    _run(stub, {"direction": "LONG"})
    assert calls == []


def test_roe_stop_latches_reduce_only_close():
    stub, calls, state = _rstub(long=True)
    _arm_long(stub)
    _run(stub, None, _vbar(close=96.01))
    assert calls == []
    _run(stub, None, _vbar(close=96.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(flat=True, positions=[], pending=True)
    _run(stub, {"direction": "LONG"})
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    _run(stub, {"direction": "LONG"})
    assert not stub._exit_pending and ("enter", _Side.BUY) not in calls
    _run(stub, {"direction": "LONG"})
    assert calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_entry_state_from_cached_position():
    stub, calls, _ = _rstub(short=True, avg=200.0, opened=0)
    _run(stub, None, _vbar(close=207.99, ts=_HOUR))
    assert calls == []
    assert stub._entry_price == 200.0 and stub._entry_side == _Side.SELL and stub._entry_leverage == 3.0
    _run(stub, None, _vbar(close=208.0, ts=2 * _HOUR))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_timeout_uses_ts_opened():
    stub, calls, _ = _rstub(long=True, avg=100.0, opened=_HOUR)
    _run(stub, None, _vbar(close=100.0, ts=48 * _HOUR))
    assert calls == []
    _run(stub, None, _vbar(close=100.0, ts=49 * _HOUR))
    assert calls == [("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _rstub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
