import ast
import datetime as dt
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.orangutan import strategy as strategy_module
from strategies.orangutan.scoring import build_thesis, sizing_for
from strategies.orangutan.strategy import BANDS, Orangutan, OrangutanConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000
SOURCE_MAX_LEVERAGE = 5.0


def test_preset_constructs_and_resolves_bar_types():
    strategy = Orangutan(_config())
    assert strategy.signal_bar_type == strategy.config.bar_type
    assert strategy.trend_composite_bar_type is not None
    assert strategy.daily_composite_bar_type is not None


def test_research_preset_matches_default_strategy_block():
    research = json.loads((PACKAGE / "configs/research.json").read_text())
    assert research["strategy"] == _preset()["strategy"]


def test_local_discovery():
    descriptor = resolve_strategy("orangutan", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Orangutan
    assert descriptor.config_cls is OrangutanConfig


def test_thesis_scoring_still_returns_source_tier_sizing():
    closes_1h = [100.0 + i for i in range(30)]
    closes_4h = [100.0 + 4 * i for i in range(8)]
    lows = [90.0 + i for i in range(10)]
    highs = [110.0 + i for i in range(10)]
    thesis = build_thesis(closes_1h, closes_4h, lows, highs, {"min_score": 1.0})
    assert thesis is not None and thesis["direction"] == "LONG"
    assert (thesis["leverage"], thesis["margin_pct"]) == sizing_for(thesis["band"], thesis["size_scale"], {})


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = Orangutan._position_quantity(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return OrangutanConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Orangutan(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.8)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("scale", [1.0, 0.6])
def test_band_target_notional_equals_source_notional_at_initial_equity(band, scale, capsys):
    strategy = Orangutan(_config())
    lev, mgn = sizing_for(band, scale, {})
    roe_leverage = min(lev, SOURCE_MAX_LEVERAGE)
    multiplier = strategy._size_multiplier(roe_leverage, mgn)
    assert 0 < multiplier <= 1
    source_notional = 100000.0 * (mgn / 100.0) * roe_leverage
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = Orangutan._position_quantity(stub, 100.0, multiplier)
    event = _event(capsys)
    assert event["context"]["target_notional"] == pytest.approx(source_notional)
    assert float(quantity) == pytest.approx(source_notional / 200.0, abs=0.01)


# --- exits, latch and entry gating --------------------------------------------------


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None, entry_leverage=5.0):
    calls = []
    state = {"flat": flat, "pending": pending,
             "positions": [] if flat else [SimpleNamespace(avg_px_open=avg_px_open)]}
    cfg = SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT})
    stub = SimpleNamespace(
        id="S-1", config=cfg, instrument=object(), log=SimpleNamespace(info=lambda m: None),
        clock=SimpleNamespace(utc_now=lambda: dt.datetime(2026, 9, 1)),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"]),
        cache=SimpleNamespace(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _closes_1h=[100.0] * 30, _closes_4h=[100.0] * 6, _daily_lows=[99.0] * 6,
        _daily_highs=[101.0] * 6,
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=entry_leverage, _entry_ns=0, _peak_roe_pct=0.0,
        _last_signal_ns=None, _last_entry_ns=None, _entries_today=0, _entry_day=None,
        _exit_pending=False,
        _is_trend_bar=lambda bar: False, _is_daily_bar=lambda bar: False,
        _is_signal_bar=lambda bar: True, _append_bar=lambda bar: None,
        _enter=lambda side, price, lev, mult, ts: calls.append(("enter", side, price, lev, mult)),
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_recently_signaled", "_can_enter", "_size_multiplier", "_tier_sizing_for"):
        setattr(stub, name, MethodType(getattr(Orangutan, name), stub)
                if name != "_tier_sizing_for" else Orangutan._tier_sizing_for)
    return stub, calls, state


def _bar(close, ts=HOUR):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _thesis(direction="LONG", leverage=5.0, margin_pct=16.0):
    return {"direction": direction, "leverage": leverage, "margin_pct": margin_pct}


def _on_bar(stub, bar, thesis=None):
    with patch.object(strategy_module, "build_thesis", return_value=thesis):
        Orangutan.on_bar(stub, bar)


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): stop at ROE -20 with tier leverage 5 -> price 96.
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(96.01))
    assert calls == []
    _on_bar(stub, _bar(96.0, 2 * HOUR))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.SELL)
    _on_bar(stub, _bar(104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(flat=False)
    stub._exit_pending = True
    _on_bar(stub, _bar(100.0), thesis=_thesis())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    _on_bar(stub, _bar(100.0, 2 * HOUR), thesis=_thesis())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _on_bar(stub, _bar(100.0, 3 * HOUR), thesis=_thesis())
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 5.0, 1.0)


def test_restart_open_position_without_entry_state_is_closed():
    stub, calls, _ = _stub(flat=False, entry_side=None)
    _on_bar(stub, _bar(100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_open_position_never_adds():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(100.0), thesis=_thesis())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(flat=True, pending=True)
    _on_bar(stub, _bar(100.0), thesis=_thesis())
    assert calls == []


@pytest.mark.parametrize("leverage,margin_pct,expected", [
    (5.0, 16.0, 1.0),
    (5.0, 9.6, 0.6),
    (4.0, 12.0, 0.6),
    (3.0, 8.0, 0.3),
])
def test_entry_passes_tier_roe_leverage_and_bounded_multiplier(leverage, margin_pct, expected):
    stub, calls, _ = _stub(flat=True)
    _on_bar(stub, _bar(100.0), thesis=_thesis(leverage=leverage, margin_pct=margin_pct))
    (_, side, price, lev, mult), = calls
    assert side == OrderSide.BUY and price == 100.0
    assert lev == leverage and mult == pytest.approx(expected)


def test_short_thesis_ignored_when_shorts_disabled():
    stub, calls, _ = _stub(flat=True)
    _on_bar(stub, _bar(100.0), thesis=_thesis(direction="SHORT"))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.96},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_roe_pct": 0.05},
    {"stop_loss_roe_pct": 300.0},
    {"mixed_size_scale": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Orangutan(_config(**overrides))
