import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hornet import Hornet, HornetConfig
from strategies.hornet import strategy as strategy_module
from strategies.hornet.scoring import build_thesis

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides) -> HornetConfig:
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HornetConfig(**cfg)


def test_preset_constructs_and_resolves_bar_types():
    strategy = Hornet(_config())
    assert strategy.signal_bar_type == strategy.config.bar_type
    assert strategy.trend_composite_bar_type is not None
    assert strategy.config.roe_leverage == 4.0


def test_research_preset_matches_default_strategy_block():
    assert _preset("research")["strategy"] == _preset()["strategy"]


def test_trailing_lock_ladder():
    assert strategy_module._trailing_lock_pct(5.0) is None
    assert strategy_module._trailing_lock_pct(10.0) == 0.0
    assert strategy_module._trailing_lock_pct(100.0) == 85.0


def test_build_thesis_returns_none_or_direction():
    closes = [100.0 + 0.2 * i for i in range(20)]
    lows = [c - 1 for c in closes]
    highs = [c + 1 for c in closes]
    thesis = build_thesis(closes, lows, highs, lows[:10], highs[:10], lows[:10], highs[:10], {
        "trend_lookback": 6, "min_score": 5.0, "mom_strong_pct": 1.0, "mom_moderate_pct": 0.5,
    })
    assert thesis is None or thesis["direction"] in {"LONG", "SHORT"}


# --- Strategy Refactor V3 contract -------------------------------------------------


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Hornet._position_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "hornet"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


# --- exits, latch and entry gating --------------------------------------------------


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None, net_long=False):
    calls = []
    state = {"flat": flat, "pending": pending, "long": net_long,
             "positions": [] if flat else [SimpleNamespace(avg_px_open=avg_px_open)]}
    cfg = SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT})
    stub = SimpleNamespace(
        id="S-1", config=cfg, instrument=object(), log=SimpleNamespace(info=lambda m: None),
        clock=SimpleNamespace(utc_now=lambda: __import__("datetime").datetime(2026, 9, 1)),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"],
                                  is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: False),
        cache=SimpleNamespace(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _closes_1h=[100.0] * 20, _lows_1h=[99.0] * 20, _highs_1h=[101.0] * 20,
        _trend_lows=[99.0] * 10, _trend_highs=[101.0] * 10,
        _daily_lows=[99.0] * 10, _daily_highs=[101.0] * 10,
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=4.0, _entry_ns=0, _peak_roe_pct=0.0,
        _last_signal_ns=None, _last_entry_ns=None, _entries_today=0, _entry_day=None,
        _exit_pending=False,
        _is_trend_bar=lambda bar: getattr(bar, "trend", False),
        _is_daily_bar=lambda bar: False,
        _is_signal_bar=lambda bar: not getattr(bar, "trend", False),
        _append_bar=lambda bar: None,
        _enter=lambda side, price, leverage, ts: calls.append(("enter", side, price, leverage)),
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_recently_signaled", "_can_enter", "_maybe_exit_on_trend"):
        setattr(stub, name, MethodType(getattr(Hornet, name), stub))
    return stub, calls, state


def _bar(close, ts=HOUR, trend=False):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts, trend=trend)


def _on_bar(stub, bar, thesis):
    with patch.object(strategy_module, "build_thesis", return_value=thesis):
        Hornet.on_bar(stub, bar)


def test_flat_signal_enters_with_roe_leverage():
    stub, calls, _ = _stub()
    _on_bar(stub, _bar(100.0), {"direction": "LONG"})
    assert calls == [("enter", OrderSide.BUY, 100.0, 4.0)]


def test_short_signal_ignored_when_shorts_disabled():
    stub, calls, _ = _stub()
    _on_bar(stub, _bar(100.0), {"direction": "SHORT"})
    assert calls == []


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): stop at ROE -15 with roe_leverage 4 -> price 96.25.
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(96.26), None)
    assert calls == []
    _on_bar(stub, _bar(96.25, 2 * HOUR), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    _on_bar(stub, _bar(103.75), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_hard_timeout_closes():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    stub._entry_ns = HOUR
    _on_bar(stub, _bar(100.5, 72 * HOUR), None)
    assert calls == []
    _on_bar(stub, _bar(100.5, 73 * HOUR), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_trend_flip_on_4h_bar_latches_close():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY, net_long=True)
    with patch.object(strategy_module, "trend_structure", return_value=("BEARISH", 1.0)):
        Hornet.on_bar(stub, _bar(100.0, trend=True))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    thesis = {"direction": "LONG"}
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
    _on_bar(stub, _bar(100.0), None)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_open_position_never_adds_or_reverses_on_signal():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    _on_bar(stub, _bar(100.0), {"direction": "LONG"})
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub2, _bar(100.0), {"direction": "LONG"})
    assert calls2 == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(flat=True, pending=True)
    _on_bar(stub, _bar(100.0), {"direction": "LONG"})
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_roe_pct": 0.05},
    {"stop_loss_roe_pct": 400.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Hornet(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Hornet(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing: margin_pct 18% x min(leverage 4, max_leverage 5) = 0.72 of equity.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.72)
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
