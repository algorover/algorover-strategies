"""Manta package tests (Strategy Refactor V3)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.manta import strategy as module
from strategies.manta.scoring import margin_tier_pct, timeframe_bias
from strategies.manta.strategy import MAX_TIER_MULTIPLIER, Manta, MantaConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
MINUTE = 60_000_000_000


def test_score_tiers_and_bias():
    assert [margin_tier_pct(s, 1.0) for s in (7.0, 8.0, 9.0)] == [1.0, 1.25, 1.5]
    assert MAX_TIER_MULTIPLIER == 1.5
    assert timeframe_bias([]) in {"NEUTRAL", "BULLISH", "BEARISH"}


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(name: str = "default", **overrides):
    cfg = {**_preset(name)["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MantaConfig(**cfg)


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
        result = Manta._position_quantity(stub, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "manta"


def test_max_score_tier_fits_envelope_and_scales_target(capsys):
    cfg = _preset()["strategy"]
    top = _size(_sizing_stub(), strategy_size_multiplier=MAX_TIER_MULTIPLIER)
    event = _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] * 1.5 / (100.0 * 2.0)
    assert float(top) == pytest.approx(expected, abs=0.01)
    assert event["context"]["strategy_size_multiplier"] == 1.5
    # Top tier on top of an existing base-size position is rejected.
    assert _size(_sizing_stub(), gross=cfg["initial_capital"] * _sizing_stub().config.max_equivalent_leverage,
                 strategy_size_multiplier=MAX_TIER_MULTIPLIER) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


@pytest.mark.parametrize("name,notional,roe", [("default", 0.4, 4.0), ("research", 0.6, 5.0)])
def test_preset_loads_and_matches_venue_and_manifest(name, notional, roe):
    preset = _preset(name)
    strategy = Manta(_config(name))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source margin_pct x leverage (default 10% x 4, research 12% x 5).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(notional)
    assert strategy.config.roe_leverage == roe
    assert (strategy.config.order_fraction * MAX_TIER_MULTIPLIER
            <= strategy.config.max_total_exposure_fraction <= 1.0)
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime" and definitions[field]["editable"] is True
    assert strategy.config.order_fraction <= definitions["order_fraction"]["constraints"]["maximum"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["phase1_max_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_supported"] is True


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None):
    calls = []
    state = {"flat": flat, "pending": pending,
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
        _m15_bars=[None] * cfg.min_candles,
        _last_trigger_level=None, _last_entry_ns=None if entry_side is None else 1,
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=cfg.roe_leverage, _peak_roe_pct=0.0, _exit_pending=False,
        _record_bar=lambda bar: None, _is_signal_bar=lambda bar: True,
        _evaluate_thesis=lambda: state.get("thesis"),
        _enter=lambda side, price, mult: calls.append(("enter", side, price, mult)) or True,
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_cooldown_clear", "_is_duplicate_trigger", "_active_lock_pct"):
        setattr(stub, name, MethodType(getattr(Manta, name), stub))
    return stub, calls, state


def _bar(close, ts=15 * MINUTE):
    return NS(close=NS(as_double=lambda: close), ts_event=ts)


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): ROE stop -12 with roe_leverage 4 -> price 97.
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    Manta.on_bar(stub, _bar(97.01))
    assert calls == []
    Manta.on_bar(stub, _bar(97.0, 30 * MINUTE))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    Manta.on_bar(stub, _bar(102.99))
    assert calls == []
    Manta.on_bar(stub, _bar(103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_trailing_lock_closes_after_peak():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    Manta.on_bar(stub, _bar(103.0))  # ROE +12 -> phase-2 lock 30% of peak
    assert calls == []
    Manta.on_bar(stub, _bar(100.8))  # ROE +3.2 <= 3.6 floor
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(flat=False)
    state["thesis"] = {"direction": "LONG", "score": 9.0, "trigger_level": 100.0}
    stub._exit_pending = True
    Manta.on_bar(stub, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    Manta.on_bar(stub, _bar(100.0, 30 * MINUTE))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Manta.on_bar(stub, _bar(100.0, 45 * MINUTE))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 1.5)
    assert stub._entry_leverage == 4.0 and stub._entry_side == OrderSide.BUY


def test_restart_open_position_without_entry_state_is_closed_not_added():
    stub, calls, state = _stub(flat=False, entry_side=None)
    state["thesis"] = {"direction": "LONG", "score": 9.0, "trigger_level": 100.0}
    Manta.on_bar(stub, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_open_position_never_adds_on_signal():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    state["thesis"] = {"direction": "LONG", "score": 9.0, "trigger_level": 100.0}
    Manta.on_bar(stub, _bar(100.0))
    assert calls == []


def test_pending_order_blocks_entry_and_short_needs_allow_short():
    stub, calls, state = _stub(flat=True, pending=True)
    state["thesis"] = {"direction": "LONG", "score": 9.0, "trigger_level": 100.0}
    Manta.on_bar(stub, _bar(100.0))
    stub2, calls2, state2 = _stub(flat=True)
    state2["thesis"] = {"direction": "SHORT", "score": 9.0, "trigger_level": 100.0}
    Manta.on_bar(stub2, _bar(100.0))
    assert calls == [] and calls2 == []


def test_rejected_sizing_records_no_entry_state():
    stub, calls, state = _stub(flat=True)
    state["thesis"] = {"direction": "LONG", "score": 7.0, "trigger_level": 100.0}
    stub._enter = lambda side, price, mult: calls.append(("enter", side, price, mult)) and False
    Manta.on_bar(stub, _bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 1.0)]
    assert stub._entry_side is None and stub._last_entry_ns == 15 * MINUTE


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"phase1_max_loss_pct": 0.05},
    {"phase1_max_loss_pct": 400.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Manta(_config(**overrides))
