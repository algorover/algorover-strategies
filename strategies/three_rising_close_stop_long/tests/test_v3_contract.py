"""Strategy Refactor V3 managed sizing, stop latch and restart tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.three_rising_close_stop_long import strategy as module
from strategies.three_rising_close_stop_long import ThreeRisingCloseStopLong
from strategies.three_rising_close_stop_long import ThreeRisingCloseStopLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = ThreeRisingCloseStopLong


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
        result = CLS._qty(strategy, 100.0)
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
    assert event["strategy_slug"] == "three-rising-close-stop-long"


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


def _stub(*, flat_after: int, state_tuple=(False, False, 100.0), avg=100.0, pending=False,
          stop=0.0):
    calls, state = [], {"bars": 0}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=11.0),
        signal_bar_type="BAR", instrument=object(), id="S", _exit_pending=False,
        _stop_price=stop, _closes=[90.0, 95.0, 100.0],
        _advance=lambda bar, trade: state_tuple,
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["bars"] < flat_after else [])),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    for name in ("_latch_exit", "_restore_stop"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close=100.0):
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close))


def test_stop_hit_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(flat_after=2, state_tuple=(False, False, 88.0), stop=89.0)
    CLS.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["bars"] = 1
    stub._advance = lambda bar, trade: (False, False, 99.0)
    CLS.on_bar(stub, _bar())
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter.assert_not_called()
    state["bars"] = 2
    CLS.on_bar(stub, _bar())
    assert not stub._exit_pending


def test_latch_waits_for_pending_orders_and_blocks_entry():
    stub, calls, _ = _stub(flat_after=0, state_tuple=(True, False, 99.0), pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar())
    assert calls == ["cancel"] and stub._exit_pending
    stub._enter.assert_not_called()


def test_restart_rebuilds_stop_from_avg_px_open_then_triggers():
    stub, calls, _ = _stub(flat_after=5, state_tuple=(False, False, 95.0), avg=100.0)
    CLS.on_bar(stub, _bar())
    assert calls == [] and stub._stop_price == pytest.approx(89.0)
    stub._advance = lambda bar, trade: (False, False, 89.0)
    CLS.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_restart_without_average_price_latch_closes():
    stub, calls, _ = _stub(flat_after=5, avg=0.0)
    CLS.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter.assert_not_called()


def test_long_signal_while_long_does_not_add():
    stub, calls, _ = _stub(flat_after=5, state_tuple=(True, False, 99.0), stop=80.0)
    CLS.on_bar(stub, _bar())
    stub._enter.assert_not_called()
    assert stub._stop_price == pytest.approx(95.0 * 0.89)  # close[1]


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        CLS(ThreeRisingCloseStopLongConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE,
                                           order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        CLS(ThreeRisingCloseStopLongConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE,
                                           stop_loss_pct=0.01))


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = ThreeRisingCloseStopLongConfig.parse(json.dumps(preset))
    CLS(config)
    assert config.leverage * config.order_fraction == pytest.approx(0.3)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] == 0.1
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
