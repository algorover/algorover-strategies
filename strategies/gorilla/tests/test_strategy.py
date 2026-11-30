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

from strategies.gorilla import strategy as strategy_module
from strategies.gorilla.scoring import sizing_for
from strategies.gorilla.strategy import BANDS, Gorilla, GorillaConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000
# Source preset tier dictionaries before the scalar expansion.
SOURCE_LEVERAGE_TIERS = {"apex": 5.0, "good": 4.0, "base": 3.0}
SOURCE_MARGIN_PCT_TIERS = {"apex": 16.0, "good": 12.0, "base": 8.0}
SOURCE_MAX_LEVERAGE = 5.0


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides) -> GorillaConfig:
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return GorillaConfig(**cfg)


def test_preset_constructs_and_resolves_bar_types():
    strategy = Gorilla(_config())
    assert strategy.signal_bar_type == strategy.config.bar_type
    assert strategy.trend_composite_bar_type is not None
    assert strategy.daily_composite_bar_type is not None


def test_research_preset_matches_default_strategy_block():
    assert _preset("research")["strategy"] == _preset()["strategy"]


def test_local_discovery():
    descriptor = resolve_strategy("gorilla", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Gorilla
    assert descriptor.config_cls is GorillaConfig


def test_scalar_tiers_equal_source_dictionaries():
    strategy = Gorilla(_config())
    inputs = strategy._scoring_inputs()
    assert inputs["leverage_tiers"] == SOURCE_LEVERAGE_TIERS
    assert inputs["margin_pct_tiers"] == SOURCE_MARGIN_PCT_TIERS
    source_inputs = {**inputs, "leverage_tiers": SOURCE_LEVERAGE_TIERS,
                     "margin_pct_tiers": SOURCE_MARGIN_PCT_TIERS}
    for band in BANDS:
        for scale in (1.0, 0.7, 0.6):
            lev, mgn = sizing_for(band, scale, source_inputs)
            assert strategy._tier_sizing(band, scale) == (min(lev, SOURCE_MAX_LEVERAGE), mgn)


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("scale", [1.0, 0.7, 0.6])
def test_band_target_notional_equals_source_notional_at_initial_equity(band, scale, capsys):
    strategy = Gorilla(_config())
    multiplier = strategy._size_multiplier(band, scale)
    assert 0 < multiplier <= 1
    source_inputs = {**strategy._scoring_inputs(), "leverage_tiers": SOURCE_LEVERAGE_TIERS,
                     "margin_pct_tiers": SOURCE_MARGIN_PCT_TIERS}
    lev, mgn = sizing_for(band, scale, source_inputs)
    source_notional = 100000.0 * (mgn / 100.0) * min(lev, SOURCE_MAX_LEVERAGE)
    stub = _sizing_stub()
    quantity = _size(stub, multiplier=multiplier)
    event = _event(capsys)
    assert event["context"]["target_notional"] == pytest.approx(source_notional)
    assert float(quantity) == pytest.approx(source_notional / 200.0, abs=0.01)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, multiplier=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    args = (100.0,) if multiplier is None else (100.0, multiplier)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Gorilla._position_quantity(stub, *args)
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
    assert event["strategy_slug"] == "gorilla"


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


def test_smallest_band_still_rejected_with_existing_position(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, gross=cap - 1.0, multiplier=0.18) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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
        _closes_1h=[100.0] * 30, _lows_1h=[99.0] * 30, _highs_1h=[101.0] * 30,
        _closes_4h=[100.0] * 6, _lows_4h=[99.0] * 6, _highs_4h=[101.0] * 6,
        _closes_1d=[100.0] * 3,
        _posture={"preferred_side": "LONG", "mode": "risk_on", "size_scale": 1.0},
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=entry_leverage, _entry_ns=0, _peak_roe_pct=0.0,
        _last_signal_ns=None, _last_entry_ns=None, _entries_today=0, _entry_day=None,
        _exit_pending=False,
        _is_trend_bar=lambda bar: False, _is_daily_bar=lambda bar: False,
        _is_signal_bar=lambda bar: True, _append_bar=lambda bar: None,
        _maybe_rebuild_posture=lambda bar: None,
        _enter=lambda side, price, lev, mult, ts: calls.append(("enter", side, price, lev, mult)),
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_recently_signaled", "_can_enter", "_candidate_side", "_scoring_inputs",
                 "_tier_sizing", "_tier_notional_fraction", "_size_multiplier"):
        setattr(stub, name, MethodType(getattr(Gorilla, name), stub))
    return stub, calls, state


def _bar(close, ts=HOUR):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _on_bar(stub, bar, score=None):
    scored = None if score is None else {"score": score}
    with patch.object(strategy_module, "score_candidate", return_value=scored):
        Gorilla.on_bar(stub, bar)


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
    _on_bar(stub, _bar(100.0), score=9.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    _on_bar(stub, _bar(100.0, 2 * HOUR), score=9.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _on_bar(stub, _bar(100.0, 3 * HOUR), score=9.0)
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 5.0, 1.0)


def test_restart_open_position_without_entry_state_is_closed():
    stub, calls, _ = _stub(flat=False, entry_side=None)
    _on_bar(stub, _bar(100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_open_position_never_adds():
    stub, calls, _ = _stub(flat=False, entry_side=OrderSide.BUY)
    _on_bar(stub, _bar(100.0), score=9.0)
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(flat=True, pending=True)
    _on_bar(stub, _bar(100.0), score=9.0)
    assert calls == []


@pytest.mark.parametrize("score,posture,expected", [
    (9.0, ("risk_on", 1.0), (5.0, 1.0)),
    (7.5, ("risk_on", 1.0), (4.0, 0.6)),
    (6.5, ("risk_on", 1.0), (3.0, 0.3)),
    (9.0, ("mixed", 0.6), (5.0, 0.6)),
])
def test_entry_passes_band_roe_leverage_and_bounded_multiplier(score, posture, expected):
    stub, calls, _ = _stub(flat=True)
    stub._posture = {"preferred_side": "LONG", "mode": posture[0], "size_scale": posture[1]}
    _on_bar(stub, _bar(100.0), score=score)
    (_, side, price, lev, mult), = calls
    assert side == OrderSide.BUY and price == 100.0
    assert lev == expected[0] and mult == pytest.approx(expected[1])


def test_short_candidate_ignored_when_shorts_disabled():
    stub, calls, _ = _stub(flat=True)
    stub._posture = {"preferred_side": "SHORT", "mode": "risk_off", "size_scale": 0.7}
    _on_bar(stub, _bar(100.0), score=9.0)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.96},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_roe_pct": 0.05},
    {"stop_loss_roe_pct": 300.0},
    {"mixed_size_scale": 1.2},
    {"margin_pct_tier_good": 30.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Gorilla(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Gorilla(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source apex sizing: margin 16% x tier leverage 5 = 0.80 of equity.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.8)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_roe_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for d in manifest["parameter_definitions"]:
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
