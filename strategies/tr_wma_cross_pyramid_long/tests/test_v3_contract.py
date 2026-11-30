"""Strategy Refactor V3 managed legs, leg bound, stop and exit-latch tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tr_wma_cross_pyramid_long import strategy as module
from strategies.tr_wma_cross_pyramid_long import TrWmaCrossPyramidLong as CLS
from strategies.tr_wma_cross_pyramid_long import TrWmaCrossPyramidLongConfig as CFG

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("SOLUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    return SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), **overrides}), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, leg=0):
    snapshot = SimpleNamespace(current_equity=equity or strategy.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._leg_qty(strategy, 100.0, leg)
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
    assert event["strategy_slug"] == "tr-wma-cross-pyramid-long"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_last_leg_multiplier_fits_and_extra_leg_is_rejected(capsys):
    strategy = _sizing_strategy()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction
    c = strategy.config
    unit = c.initial_capital * c.leverage * c.order_fraction
    last = _size(strategy, gross=8 * unit, leg=4)  # legs 1+1+2+4 filled, fifth leg is 8 units
    assert float(last) == pytest.approx(8 * unit / 200.0, abs=0.01)
    capsys.readouterr()
    assert _size(strategy, gross=16 * unit, leg=4) is None  # a sixth 8-unit leg would breach
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, flat_after: int, avg=100.0, pending=False, legs=0, cycle=False,
          signals=None):
    calls, state = [], {"bars": 0}
    stub = SimpleNamespace(
        config=SimpleNamespace(**_preset()), signal_bar_type="BAR", instrument=object(),
        id="S", _exit_pending=False, _legs=legs, _cycle_active=cycle,
        _advance=lambda bar, trade: signals or {"long_fresh": False, "short_fresh": False,
                                                 "short_sig": False},
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["bars"] < flat_after else [])),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter_leg=Mock(),
    )
    for name in ("_latch_exit", "_reset_cycle", "_average_entry", "_open_profit_pct"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close, low=None):
    low = close if low is None else low
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close),
                           low=SimpleNamespace(as_double=lambda: low))


def test_fifth_leg_submitted_then_no_sixth_attempt():
    fresh = {"long_fresh": True, "short_fresh": False, "short_sig": False}
    stub, calls, _ = _stub(flat_after=9, legs=4, cycle=True, signals=fresh, avg=100.0)
    CLS.on_bar(stub, _bar(90.0))  # -10% open profit < add_loss_pct
    stub._enter_leg.assert_called_once_with(90.0, 4)
    assert stub._legs == 5
    CLS.on_bar(stub, _bar(85.0))
    assert stub._enter_leg.call_count == 1 and calls == []


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(flat_after=2, legs=3, cycle=True, avg=100.0)
    CLS.on_bar(stub, _bar(75.0, low=70.0))  # low 30% under the average fill
    assert calls == ["cancel", ("close", True)] and stub._exit_pending and stub._legs == 0
    state["bars"] = 1
    CLS.on_bar(stub, _bar(99.0))
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter_leg.assert_not_called()


def test_stop_boundary_and_profit_exit():
    stub, calls, _ = _stub(flat_after=9, avg=100.0)
    CLS.on_bar(stub, _bar(71.0, low=70.01))
    assert calls == []
    profit = {"long_fresh": False, "short_fresh": True, "short_sig": True}
    stub, calls, _ = _stub(flat_after=9, avg=100.0, signals=profit)
    CLS.on_bar(stub, _bar(101.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _stub(flat_after=0, pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar(99.0))
    assert calls == ["cancel"] and stub._exit_pending
    stub._enter_leg.assert_not_called()


def test_restart_position_gets_stop_but_no_add():
    fresh = {"long_fresh": True, "short_fresh": False, "short_sig": False}
    stub, calls, _ = _stub(flat_after=9, avg=100.0, signals=fresh)
    CLS.on_bar(stub, _bar(80.0, low=79.0))
    assert calls == []
    stub._enter_leg.assert_not_called()
    stub, calls, _ = _stub(flat_after=9, avg=0.0)
    CLS.on_bar(stub, _bar(80.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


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


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.03))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=0.01))
    with pytest.raises(ValueError, match="max_pyramid_legs"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, max_pyramid_legs=6))


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = CFG.parse(json.dumps(preset))
    CLS(config)
    assert config.order_fraction * 16 == pytest.approx(0.3)  # legacy notional_fraction
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
