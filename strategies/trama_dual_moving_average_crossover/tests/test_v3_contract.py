"""Strategy Refactor V3 managed sizing, close-then-open reversal and exit-latch tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trama_dual_moving_average_crossover import strategy as module
from strategies.trama_dual_moving_average_crossover import TramaDualMovingAverageCrossover as CLS
from strategies.trama_dual_moving_average_crossover import (
    TramaDualMovingAverageCrossoverConfig as CFG,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._quantity(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [10.0, 5.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    c = _preset()
    quantity = _size(_sizing_strategy(leverage=leverage))
    expected = c["initial_capital"] * leverage * c["order_fraction"] / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "trama-dual-moving-average-crossover"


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
    assert not attrs & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, side=None, avg=100.0, pending=False, origin=None, commands=()):
    calls, state = [], {"side": side}
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), "instrument_id": INSTRUMENT}),
        signal_bar_type="BAR", instrument=object(), id="S", _exit_pending=False,
        _deferred_entry=None, pending_entry_origin=None, active_entry_origin=origin,
        entry_price=None, signal=SimpleNamespace(update=lambda close: list(commands)),
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["side"] == "LONG",
                                  is_net_short=lambda ident: state["side"] == "SHORT",
                                  is_flat=lambda ident: state["side"] is None),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["side"] else [])),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(return_value=True),
    )
    for name in ("_latch_exit", "_enter_if_actionable", "_exit_protected_position",
                 "_average_entry"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close=100.0, high=None, low=None):
    high = close if high is None else high
    low = close if low is None else low
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side="LONG", commands=[("SHORT", "SMA")])
    CLS.on_bar(stub, _bar())
    assert calls == [("close", True)]
    stub._submit_entry.assert_not_called()
    assert stub._deferred_entry == ("SHORT", "SMA", 100.0)
    state["side"] = None
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub._submit_entry.assert_called_once_with("SHORT", "SMA", 100.0)


def test_reversal_not_opened_while_orders_pending_or_side_open():
    stub, calls, state = _stub(side="LONG", commands=[("SHORT", "TRAMA")])
    CLS.on_bar(stub, _bar())
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))  # still long
    stub._submit_entry.assert_not_called()


def test_sma_position_uses_fallback_stop_and_latches():
    stub, calls, state = _stub(side="LONG", origin="SMA")
    CLS.on_bar(stub, _bar(95.0, low=90.01))
    assert calls == []
    CLS.on_bar(stub, _bar(95.0, low=90.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    CLS.on_bar(stub, _bar(100.0))  # still open: keep closing, no entry
    assert calls[-2:] == ["cancel", ("close", True)]
    state["side"] = None
    CLS.on_bar(stub, _bar(100.0))
    assert not stub._exit_pending


def test_trama_position_keeps_source_bracket():
    stub, calls, _ = _stub(side="SHORT", origin="TRAMA")
    CLS.on_bar(stub, _bar(100.0, high=100.75))
    assert calls == ["cancel", ("close", True)]


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _stub(side=None, pending=True, commands=[("LONG", "SMA")])
    stub._exit_pending = True
    CLS.on_bar(stub, _bar())
    assert calls == ["cancel"] and stub._exit_pending
    stub._submit_entry.assert_not_called()


def test_restart_unknown_origin_uses_avg_px_open_or_latch_closes():
    stub, calls, _ = _stub(side="SHORT", avg=100.0)
    CLS.on_bar(stub, _bar(105.0, high=110.0))
    assert calls == ["cancel", ("close", True)]
    stub, calls, _ = _stub(side="LONG", avg=0.0)
    CLS.on_bar(stub, _bar(100.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.1))
    with pytest.raises(ValueError, match="fallback_stop_loss_pct"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, fallback_stop_loss_pct=0.01))


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = CFG.parse(json.dumps(preset))
    CLS(config)
    assert config.order_fraction == pytest.approx(63939.3 / (100000.0 * 10.0), abs=1e-6)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["shorting_supported"] is True
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
