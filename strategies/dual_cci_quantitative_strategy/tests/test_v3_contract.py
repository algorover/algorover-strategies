"""Strategy Refactor V3 contract tests: managed sizing, loss exit, exit latch, reversal."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_cci_quantitative_strategy import strategy as strategy_module
from strategies.dual_cci_quantitative_strategy.strategy import DualCciQuantitativeStrategy, DualCciQuantitativeStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-cci-quantitative-strategy"
STOP_FIELD = "stop_loss_pct"
INSTRUMENT = "INSTRUMENT-ID"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualCciQuantitativeStrategy._qty(stub, 100.0)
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
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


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
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_only_the_sized_entry_submits_orders():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    owners = set()
    for func in ast.walk(tree):
        if isinstance(func, ast.FunctionDef):
            for node in ast.walk(func):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "submit_order"):
                    owners.add(func.name)
    assert owners == {"_enter"}
    enter = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "_enter")
    assert "_qty" in {n.attr for n in ast.walk(enter) if isinstance(n, ast.Attribute)}


def _helper_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, **{STOP_FIELD: 10.0}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_guard_exit", "_stop_hit", "_latch_exit", "_is_flat", "_open", "on_position_closed"):
        if name in vars(DualCciQuantitativeStrategy):
            setattr(stub, name, MethodType(getattr(DualCciQuantitativeStrategy, name), stub))
    return stub, calls, state


def test_long_loss_exit_boundary_closes_reduce_only_and_latches():
    stub, calls, _ = _helper_stub(long=True, avg_px_open=100.0)
    assert stub._guard_exit(101.0, 90.01) is False and calls == []
    assert stub._guard_exit(101.0, 90.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_loss_exit_uses_actual_average_entry():
    stub, calls, _ = _helper_stub(short=True, avg_px_open=100.0)
    assert stub._guard_exit(109.99, 99.0) is False and calls == []
    assert stub._guard_exit(110.0, 99.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _helper_stub(long=True, open_positions=[])
    assert stub._guard_exit(101.0, 99.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _helper_stub(long=True, avg_px_open=100.0)
    assert stub._guard_exit(101.0, 80.0) is True
    state.update(long=False, positions=[], pending=True)
    assert stub._guard_exit(101.0, 99.0) is True and stub._exit_pending is True
    assert calls[-1] == ("cancel", INSTRUMENT)
    state["pending"] = False
    assert stub._guard_exit(101.0, 99.0) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_after_flat_without_pending():
    stub, calls, state = _helper_stub(short=True)
    stub._open(OrderSide.BUY, 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    # Still exposed: the deferred entry is dropped, never opened alongside the old side.
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._open(OrderSide.BUY, 101.0)
    state.update(short=False, positions=[], pending=True)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["pending"] = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_deferred_entry_dropped_while_exit_latched():
    stub, calls, state = _helper_stub()
    stub._deferred_entry = (OrderSide.SELL, 99.0)
    stub._exit_pending = True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls == []


def test_same_side_or_pending_does_not_open():
    stub, calls, _ = _helper_stub(long=True)
    stub._open(OrderSide.BUY, 100.0)
    stub2, calls2, _ = _helper_stub(pending=True)
    stub2._open(OrderSide.BUY, 100.0)
    assert calls == [] and calls2 == []
    stub3, calls3, _ = _helper_stub()
    stub3._open(OrderSide.SELL, 100.0)
    assert calls3 == [("enter", OrderSide.SELL, 100.0)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualCciQuantitativeStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 2.0, "max_total_exposure_fraction": 1.0},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {STOP_FIELD: 0.05},
    {STOP_FIELD: 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualCciQuantitativeStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualCciQuantitativeStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    c = strategy.config
    for venue in preset["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    assert c.leverage == profile["default_leverage"] <= profile["maximum_supported_leverage"]
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    assert c.max_equivalent_leverage >= c.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_FIELD]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, pending=False, signals=(True, False), direction=0, position=None):
    calls = []
    state = {"long": position == "LONG", "short": position == "SHORT"}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type="BAR", _exit_pending=False, _deferred_entry=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT, direction=direction, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=100.0)]
                              if (state["long"] or state["short"]) else []),
        _signals=SimpleNamespace(update=lambda bar: signals),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _ohlc4=DualCciQuantitativeStrategy._ohlc4,
    )
    for name in ("_guard_exit", "_stop_hit", "_latch_exit", "_open"):
        setattr(stub, name, MethodType(getattr(DualCciQuantitativeStrategy, name), stub))
    return stub, calls


def _market_bar(o, h, l, c):
    return SimpleNamespace(bar_type="BAR", open=SimpleNamespace(as_double=lambda: o),
                           high=SimpleNamespace(as_double=lambda: h),
                           low=SimpleNamespace(as_double=lambda: l),
                           close=SimpleNamespace(as_double=lambda: c))


def test_flat_signal_cancels_stale_entries_then_places_ohlc4_limit():
    stub, calls = _bar_stub()
    DualCciQuantitativeStrategy.on_bar(stub, _market_bar(100.0, 104.0, 96.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("enter", OrderSide.BUY, 100.0)]


def test_signal_skipped_while_cancelled_entry_is_still_reserved():
    stub, calls = _bar_stub(pending=True)
    DualCciQuantitativeStrategy.on_bar(stub, _market_bar(100.0, 104.0, 96.0, 100.0))
    assert calls == [("cancel", INSTRUMENT)]


def test_direction_filter_and_reversal_close_first():
    stub, calls = _bar_stub(signals=(False, True), direction=1)
    DualCciQuantitativeStrategy.on_bar(stub, _market_bar(100.0, 104.0, 96.0, 100.0))
    assert calls == [("cancel", INSTRUMENT)]
    stub2, calls2 = _bar_stub(signals=(False, True), position="LONG")
    DualCciQuantitativeStrategy.on_bar(stub2, _market_bar(100.0, 104.0, 96.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._deferred_entry == (OrderSide.SELL, 100.0)


def test_bar_path_runs_loss_exit_guard_before_any_entry():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    funcs = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    path = funcs.get("_process_bar") or funcs["on_bar"]
    calls = [n for n in ast.walk(path) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    guard = [n.lineno for n in calls if n.func.attr == "_guard_exit"]
    entries = [n.lineno for n in calls if n.func.attr in {"_open", "_enter", "_apply_signal"}]
    assert guard and entries and max(guard) < min(entries)
