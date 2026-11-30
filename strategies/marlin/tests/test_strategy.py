"""Marlin package tests (Strategy Refactor V3)."""
import ast
import datetime
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.marlin import strategy as module
from strategies.marlin.scoring import trend_structure
from strategies.marlin.strategy import Marlin, MarlinConfig, _trailing_lock_pct

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000


def test_trend_structure_and_trailing_ladder():
    lows = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    highs = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert trend_structure(lows, highs, 6)[0] == "BULLISH"
    assert _trailing_lock_pct(5.0) is None
    assert _trailing_lock_pct(10.0) == 0.0
    assert _trailing_lock_pct(100.0) == 85.0


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MarlinConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return NS(
        config=NS(**cfg), portfolio=object(), cache=object(),
        instrument=NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                      make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Marlin._position_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "marlin"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}
    submits = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "submit_order"]
    assert len(submits) == 1


@pytest.mark.parametrize("name", ["default", "research"])
def test_preset_loads_and_matches_venue_and_manifest(name):
    preset = _preset(name)
    cfg = {**preset["strategy"]}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    strategy = Marlin(MarlinConfig(**cfg))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source margin_pct 15% x min(leverage 4, max_leverage 5) = notional 0.6 of equity.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.6)
    assert strategy.config.roe_leverage == 4.0
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime" and definitions[field]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_roe_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_supported"] is True
    assert profile["shorting_required"] is strategy.config.allow_short is True


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None):
    calls = []
    state = {"flat": flat, "pending": pending,
             "positions": [] if flat else [NS(avg_px_open=avg_px_open)]}
    cfg = NS(**{**_preset()["strategy"], "instrument_id": INSTRUMENT})
    stub = NS(
        id="S-1", config=cfg, instrument=object(), log=NS(info=lambda m: None),
        clock=NS(utc_now=lambda: datetime.datetime(2026, 9, 1)),
        portfolio=NS(is_flat=lambda i: state["flat"],
                     is_net_long=lambda i: not state["flat"] and stub._entry_side != OrderSide.SELL,
                     is_net_short=lambda i: not state["flat"] and stub._entry_side == OrderSide.SELL),
        cache=NS(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _closes_5m=[], _opens_5m=[], _volumes_5m=[], _closes_15m=[1.0, 1.0],
        _trend_lows=[], _trend_highs=[], _daily_lows=[], _daily_highs=[],
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=cfg.roe_leverage, _entry_ns=1, _peak_roe_pct=0.0,
        _last_signal_ns=None, _last_entry_ns=None, _entries_today=0, _entry_day=None,
        _exit_pending=False,
        _is_momentum_bar=lambda bar: False, _is_trend_bar=lambda bar: False,
        _is_daily_bar=lambda bar: False, _is_signal_bar=lambda bar: True,
        _append_bar=lambda bar: None,
        _enter=lambda side, price, leverage, ts: calls.append(("enter", side, price, leverage)),
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_recently_signaled", "_can_enter"):
        setattr(stub, name, MethodType(getattr(Marlin, name), stub))
    return stub, calls, state


def _bar(close, ts=HOUR):
    return NS(close=NS(as_double=lambda: close), ts_event=ts)


def _on_bar(stub, bar, thesis):
    with patch.object(module, "build_thesis", return_value=thesis):
        Marlin.on_bar(stub, bar)


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): ROE stop -18 with roe_leverage 4 -> price 95.5.
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(95.51), None)
    assert calls == []
    _on_bar(stub, _bar(95.5, 2 * HOUR), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    _on_bar(stub, _bar(104.49), None)
    assert calls == []
    _on_bar(stub, _bar(104.5), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    thesis = {"direction": "LONG", "score": 99.0}
    stub, calls, state = _stub(flat=False)
    stub._exit_pending = True
    _on_bar(stub, _bar(100.0), thesis)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    _on_bar(stub, _bar(100.0, 2 * HOUR), thesis)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _on_bar(stub, _bar(100.0, 3 * HOUR), thesis)
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 4.0)


def test_restart_open_position_without_entry_state_is_closed():
    stub, calls, _ = _stub(flat=False, entry_side=None)
    _on_bar(stub, _bar(100.0), {"direction": "LONG", "score": 99.0})
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_open_position_never_adds_or_reverses_on_signal():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    _on_bar(stub, _bar(100.0), {"direction": "LONG", "score": 99.0})
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub2, _bar(100.0), {"direction": "LONG", "score": 99.0})
    assert calls2 == []


def test_hard_timeout_closes_reduce_only():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(100.0, 24 * HOUR + 1), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(flat=True, pending=True)
    _on_bar(stub, _bar(100.0), {"direction": "LONG", "score": 99.0})
    assert calls == []


def test_trend_flip_exit_latches():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    stub._trend_lows = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    stub._trend_highs = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
    Marlin._maybe_exit_on_trend(stub, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_roe_pct": 0.05},
    {"stop_loss_roe_pct": 400.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Marlin(_config(**overrides))
