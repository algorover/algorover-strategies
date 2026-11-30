"""Strategy Refactor V3 contract tests: managed sizing, exposure gate, risk exit and latch."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_exponential_smoothing_trend_following import strategy as strategy_module
from strategies.dual_exponential_smoothing_trend_following.strategy import DualExponentialSmoothingTrendFollowing, DualExponentialSmoothingTrendFollowingConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-exponential-smoothing-trend-following"
SIZER = "_quantity"
STOP = "stop_loss_pct"
FLIP = True
STANCE = False
LONG_ONLY = False
BUDGET_FRACTION = 2.0


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


INSTRUMENT = _preset()["strategy"]["instrument_id"]


# --- managed sizing -----------------------------------------------------------------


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
        result = getattr(DualExponentialSmoothingTrendFollowing, SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    base = cfg["leverage"]
    one = _size(_sizing_stub(leverage=base, max_equivalent_leverage=100.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2 * base, max_equivalent_leverage=100.0))
    _event(capsys)
    expected = cfg["initial_capital"] * base * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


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


# --- risk exit, latch and flips -----------------------------------------------------


def _bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, positions=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    record = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state["positions"] = record if positions is None else positions
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(
            is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
            is_flat=lambda i: not (state["long"] or state["short"]),
        ),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stopped_side=0,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    pending_name = "_has_pending" if hasattr(DualExponentialSmoothingTrendFollowing, "_has_pending") else "_has_pending_orders"
    setattr(stub, pending_name, lambda: state["pending"])
    for name in ("_risk_exit_active", "_stop_hit", "_latch_exit", "_is_flat", "_rebalance",
                 "on_position_closed", "_execute"):
        if hasattr(DualExponentialSmoothingTrendFollowing, name):
            setattr(stub, name, MethodType(getattr(DualExponentialSmoothingTrendFollowing, name), stub))
    return stub, calls, state


def _pct():
    return float(_preset()["strategy"][STOP])


def test_long_loss_exit_triggers_exactly_at_percent_of_average_fill():
    pct = _pct()
    level = 100.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _stub(long=True)
    assert stub._risk_exit_active(_bar(101.0, level + 0.01)) is False
    assert calls == []
    assert stub._risk_exit_active(_bar(101.0, level)) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    if STANCE:
        assert stub._stopped_side == 1


@pytest.mark.skipif(LONG_ONLY, reason="long-only strategy")
def test_short_loss_exit_uses_actual_average_fill():
    pct = _pct()
    level = 100.0 * (100.0 + pct) / 100.0
    stub, calls, _ = _stub(short=True)
    assert stub._risk_exit_active(_bar(level - 0.01, 99.0)) is False
    assert stub._risk_exit_active(_bar(level, 99.0)) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, positions=[])
    assert stub._risk_exit_active(_bar(101.0, 99.0)) is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    stub._exit_pending = True
    assert stub._risk_exit_active(_bar(101.0, 99.0)) is True
    state.update(long=False, positions=[], pending=True)
    assert stub._risk_exit_active(_bar(101.0, 99.0)) is True
    assert stub._exit_pending is True
    state["pending"] = False
    assert stub._risk_exit_active(_bar(101.0, 99.0)) is False
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


@pytest.mark.skipif(not FLIP, reason="no flip topology")
def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    stub._rebalance(1, 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


@pytest.mark.skipif(not FLIP, reason="no flip topology")
def test_deferred_flip_not_opened_while_exposed_pending_or_exiting():
    for blocker in ("positions", "pending", "exit"):
        stub, calls, state = _stub(long=True)
        stub._rebalance(-1, 99.0)
        state.update(long=False)
        if blocker == "positions":
            pass  # the strategy position record is still open
        elif blocker == "pending":
            state.update(positions=[], pending=True)
        else:
            state.update(positions=[])
            stub._exit_pending = True
        stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
        assert not [c for c in calls if c[0] == "enter"], blocker


def test_flat_rebalance_or_execute_enters_through_sizing_path():
    stub, calls, _ = _stub()
    if hasattr(stub, "_rebalance"):
        stub._rebalance(1, 100.0)
    else:
        stub._execute("enter_long", 100.0)
    assert calls == [("enter", OrderSide.BUY, 100.0)]


@pytest.mark.skipif(not STANCE, reason="change- or event-driven entries")
def test_stopped_direction_waits_for_stance_change():
    stub, calls, _ = _stub()
    stub._stopped_side = 1
    stub._rebalance(1, 100.0)
    assert calls == []
    stub._rebalance(0, 100.0)
    assert stub._stopped_side == 0
    stub._rebalance(1, 100.0)
    assert calls == [("enter", OrderSide.BUY, 100.0)]


# --- configuration and preset -------------------------------------------------------


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualExponentialSmoothingTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.5, "max_total_exposure_fraction": 1.0},
    {"max_total_exposure_fraction": 1.2},
    {STOP: 0.05},
    {STOP: 100.0},
])
def test_invalid_config_rejected(overrides):
    if "order_fraction" not in overrides and "max_total_exposure_fraction" in overrides:
        overrides = {**overrides, "order_fraction": min(_preset()["strategy"]["order_fraction"], 1.0)}
    with pytest.raises(ValueError):
        DualExponentialSmoothingTrendFollowing(_config(**overrides))


def test_order_fraction_above_envelope_rejected():
    cfg = _preset()["strategy"]
    envelope = cfg["max_total_exposure_fraction"]
    with pytest.raises(ValueError):
        DualExponentialSmoothingTrendFollowing(_config(order_fraction=envelope * 1.01 if envelope < 1.0 else 1.01,
                          max_total_exposure_fraction=envelope))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualExponentialSmoothingTrendFollowing(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.9)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is (not LONG_ONLY)
