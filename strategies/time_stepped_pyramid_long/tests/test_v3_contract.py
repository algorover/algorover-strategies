"""Strategy Refactor V3 managed per-leg sizing, leg bound and exit-latch tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.time_stepped_pyramid_long import strategy as module
from strategies.time_stepped_pyramid_long import TimeSteppedPyramidLong as CLS
from strategies.time_stepped_pyramid_long import TimeSteppedPyramidLongConfig as CFG

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("HYPEUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    return SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), **overrides}), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(current_equity=equity or strategy.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._leg_qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    c = _preset()
    quantity = _size(_sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage))
    expected = c["initial_capital"] * leverage * c["order_fraction"] / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "time-stepped-pyramid-long"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_last_allowed_leg_sized_with_filled_legs_counted(capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    leg = c.initial_capital * c.leverage * c.order_fraction
    assert _size(strategy, gross=leg * (c.max_dca_entries - 1)) is not None
    assert _event(capsys)["context"]["current_gross_exposure"] == pytest.approx(leg * 5)


def _stub(*, flat_after: int, avg=100.0, pending=False, legs=0, cycle=False):
    calls, state = [], {"bars": 0}
    stub = SimpleNamespace(
        config=SimpleNamespace(**_preset()), signal_bar_type="BAR", instrument=object(),
        id="S", _exit_pending=False, _legs=legs, _cycle_active=cycle, _avg_entry=0.0,
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["bars"] < flat_after else [])),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter_leg=Mock(),
    )
    for name in ("_latch_exit", "_clear_cycle", "_refresh_avg_entry", "_check_bracket_exit"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close):
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close))


def test_last_allowed_leg_submitted_next_leg_not_attempted():
    stub, calls, _ = _stub(flat_after=9, legs=5, cycle=True)
    CLS.on_bar(stub, _bar(100.0))
    stub._enter_leg.assert_called_once()
    assert stub._legs == 6
    CLS.on_bar(stub, _bar(100.0))
    assert stub._enter_leg.call_count == 1 and calls == []


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(flat_after=2, legs=3, cycle=True)
    CLS.on_bar(stub, _bar(91.0))  # 9% under average entry
    assert calls == ["cancel", ("close", True)] and stub._exit_pending and stub._legs == 0
    state["bars"] = 1
    CLS.on_bar(stub, _bar(99.0))
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter_leg.assert_not_called()


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _stub(flat_after=0, pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar(99.0))
    assert calls == ["cancel"] and stub._exit_pending
    stub._enter_leg.assert_not_called()


def test_restart_keeps_average_brackets_without_adding():
    stub, calls, _ = _stub(flat_after=9, avg=100.0)
    CLS.on_bar(stub, _bar(95.0))
    assert calls == [] and stub._avg_entry == 100.0
    stub._enter_leg.assert_not_called()


def test_restart_without_average_price_latch_closes():
    stub, calls, _ = _stub(flat_after=9, avg=0.0)
    CLS.on_bar(stub, _bar(95.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="max_dca_entries"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.07))
    with pytest.raises(ValueError, match="stop_loss_enabled"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_enabled=False))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=0.01))


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = CFG.parse(json.dumps(preset))
    CLS(config)
    assert config.order_fraction * config.max_dca_entries == pytest.approx(0.3)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
