"""Strategy Refactor V3 contract tests: managed sizing, loss exit, exit latch."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_tracking_turtle_trading_strategy import (
    DualTrackingTurtleTradingStrategy,
    DualTrackingTurtleTradingStrategyConfig,
)
from strategies.dual_tracking_turtle_trading_strategy import strategy as strategy_module
from strategies.dual_tracking_turtle_trading_strategy.strategy import TrackingLevels

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualTrackingTurtleTradingStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualTrackingTurtleTradingStrategyConfig(**cfg)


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    # Existing exposure already equal to the budget target leaves no room for another opening.
    target = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": target}
    elif kind == "reservation":
        kwargs = {"reserved": target}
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


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(high, low, open_=None):
    return SimpleNamespace(bar_type=_config().bar_type, high=_num(high), low=_num(low),
                           open=_num(open_ if open_ is not None else (high + low) / 2))


def _stub(*, flat=True, pending=False, avg_px_open=100.0, record=True):
    calls = []
    state = {"flat": flat, "pending": pending,
             "positions": [SimpleNamespace(avg_px_open=avg_px_open)] if (record and not flat) else []}
    strategy = CLS(_config())
    stub = SimpleNamespace(
        id="S-1", config=strategy.config, signal_bar_type=strategy.signal_bar_type,
        instrument=object(),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _highs=strategy._highs, _lows=strategy._lows, _levels=TrackingLevels(None, None, None, None),
        _pending_entry=None, _entry_branch=None, _entry_price=None, _stoploss_1=None,
        _stoploss_2=None, _active_exit_stop=None, _exit_pending=False,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_in_position", "_stop_hit", "_latch_exit", "_advance", "_arm_entry",
                 "_update_exit_order", "_refresh_percent_stops", "_average_entry_price",
                 "_clear_position_state"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_loss_exit_uses_actual_average_entry_and_latches():
    stub, calls, state = _stub(flat=False, avg_px_open=100.0)
    stub._entry_branch = 1
    CLS.on_bar(stub, _bar(101.0, 95.01))
    assert calls == []
    CLS.on_bar(stub, _bar(101.0, 95.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._entry_branch is None


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(flat=True, pending=True)
    stub._exit_pending = True
    stub._pending_entry = (1, 50.0)
    CLS.on_bar(stub, _bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._pending_entry = (1, 50.0)
    CLS.on_bar(stub, _bar(101.0, 99.0, open_=100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_source_branch_stop_closes_reduce_only_through_latch():
    stub, calls, _ = _stub(flat=False, avg_px_open=100.0)
    stub._entry_branch = 1
    stub._active_exit_stop = 99.0
    CLS.on_bar(stub, _bar(101.0, 98.9))
    assert ("close", True) in calls and stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(flat=False, record=False)
    CLS.on_bar(stub, _bar(101.0, 99.0))
    assert ("close", True) in calls


def test_no_entry_while_position_open_or_pending():
    stub, calls, state = _stub(flat=False, avg_px_open=100.0)
    stub._pending_entry = (1, 50.0)
    stub._entry_branch = None
    CLS.on_bar(stub, _bar(101.0, 99.0))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, _ = _stub(flat=True, pending=True)
    stub2._pending_entry = (1, 50.0)
    CLS.on_bar(stub2, _bar(101.0, 99.0))
    assert not [c for c in calls2 if c[0] == "enter"]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {c["kind"] for c in manifest["risk_controls"]} >= {"position_control", "risk_exit"}
