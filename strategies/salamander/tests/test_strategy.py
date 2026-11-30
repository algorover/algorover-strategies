"""Salamander package tests (Strategy Refactor V3)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.salamander import strategy as module
from strategies.salamander.strategy import Salamander, SalamanderConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(name: str = "default", **overrides):
    cfg = {**_preset(name)["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return SalamanderConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return NS(
        config=NS(**cfg), portfolio=object(), cache=object(),
        instrument=NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                      make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Salamander._position_quantity(stub, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "salamander"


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
    assert preset["strategy"] == _preset()["strategy"]
    strategy = Salamander(_config(name))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue["default_leverage"] == strategy.config.leverage
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping: balance x margin_pct 10 x leverage 3.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime" and definitions[field]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["phase1_max_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'phase1_max_loss_pct': 0.05}, {'phase1_max_loss_pct': 300.0}, {'roe_leverage': 0.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Salamander(_config(**overrides))


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None):
    calls = []
    state = {"flat": flat, "pending": pending, "thesis": None,
             "positions": [] if flat else [NS(avg_px_open=avg_px_open)]}
    cfg = NS(**{**_preset()["strategy"], "instrument_id": INSTRUMENT})
    stub = NS(
        id="S-1", config=cfg, instrument=object(), log=NS(info=lambda m: None),
        portfolio=NS(is_flat=lambda i: state["flat"]),
        cache=NS(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _signal_bars=[None] * cfg.pullback_lookback_hours,
        _signaled_ts=None, _last_entry_ns=None if entry_side is None else 1,
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=cfg.roe_leverage, _peak_roe_pct=0.0, _exit_pending=False,
        _is_trend_bar=lambda bar: False, _is_daily_bar=lambda bar: False,
        _is_signal_bar=lambda bar: True,
        _evaluate_thesis=lambda: state["thesis"],
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_cooldown_clear", "_was_recently_signaled", "_active_lock_pct"):
        setattr(stub, name, MethodType(getattr(Salamander, name), stub))
    return stub, calls, state


def _bar(close, ts=HOUR):
    return NS(close=NS(as_double=lambda: close), ts_event=ts)


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): ROE stop -10 with roe_leverage 3 -> price 96.67.
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    Salamander.on_bar(stub, _bar(96.67))
    assert calls == []
    Salamander.on_bar(stub, _bar(96.66, 2 * HOUR))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    Salamander.on_bar(stub, _bar(103.33))
    assert calls == []
    Salamander.on_bar(stub, _bar(103.34))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_trailing_lock_closes_after_peak():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    Salamander.on_bar(stub, _bar(103.34))  # ROE +10.02 -> lock 1% of peak
    assert calls == []
    Salamander.on_bar(stub, _bar(100.03))  # ROE +0.09 <= 0.1002 floor
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_hard_timeout_closes():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    Salamander.on_bar(stub, _bar(100.5, 48 * HOUR + 1))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(flat=False)
    state["thesis"] = {"direction": "LONG", "score": 8.0}
    stub._exit_pending = True
    Salamander.on_bar(stub, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    Salamander.on_bar(stub, _bar(100.0, 2 * HOUR))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Salamander.on_bar(stub, _bar(100.0, 3 * HOUR))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._entry_leverage == 3.0 and stub._entry_side == OrderSide.BUY


def test_restart_open_position_without_entry_state_is_closed_not_added():
    stub, calls, state = _stub(flat=False, entry_side=None)
    state["thesis"] = {"direction": "LONG", "score": 8.0}
    Salamander.on_bar(stub, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_open_position_never_adds_on_signal():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    state["thesis"] = {"direction": "LONG", "score": 8.0}
    Salamander.on_bar(stub, _bar(100.0))
    assert calls == []


def test_pending_order_blocks_entry_and_short_needs_allow_short():
    stub, calls, state = _stub(flat=True, pending=True)
    state["thesis"] = {"direction": "LONG", "score": 8.0}
    Salamander.on_bar(stub, _bar(100.0))
    stub2, calls2, state2 = _stub(flat=True)
    state2["thesis"] = {"direction": "SHORT", "score": 8.0}
    Salamander.on_bar(stub2, _bar(100.0))
    assert calls == [] and calls2 == []


def test_rejected_sizing_records_no_entry_state():
    stub, calls, state = _stub(flat=True)
    state["thesis"] = {"direction": "LONG", "score": 8.0}
    stub._enter = lambda side, price: calls.append(("enter", side, price)) and False
    Salamander.on_bar(stub, _bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._entry_side is None and stub._last_entry_ns == HOUR


def test_detect_pullback_signal_window():
    closes = [100.0] * 24 + [95.0]
    bars = [NS(close=NS(as_double=lambda c=c: c)) for c in closes]
    direction, pct = module._detect_pullback(bars, 24, 3.0, 7.0, "BULLISH")
    assert direction == "LONG" and pct == pytest.approx(5.0)
    assert module._detect_pullback(bars, 24, 3.0, 4.0, "BULLISH") == (None, 0.0)
    assert module._detect_pullback(bars, 24, 3.0, 7.0, "NEUTRAL") == (None, 0.0)
