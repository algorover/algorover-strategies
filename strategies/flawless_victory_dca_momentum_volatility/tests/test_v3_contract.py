"""Strategy Refactor V3 contract tests for flawless_victory_dca_momentum_volatility."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.flawless_victory_dca_momentum_volatility import strategy as strategy_module
from strategies.flawless_victory_dca_momentum_volatility.strategy import (
    FlawlessVictoryDcaMomentumVolatilityStrategy as CLS,
    FlawlessVictoryDcaMomentumVolatilityStrategyConfig as CFG,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, order_fraction=0.4))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, order_fraction=0.4))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 0.4 / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "flawless-victory-dca-momentum-volatility"


def test_default_preset_sizes_configured_fraction(capsys):
    assert float(_size(_sizing_stub())) == pytest.approx(100000.0 * 0.95 / 200.0, abs=0.01)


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


def _bar_stub(*, long=False, avg_px_open=100.0, record=True, pending=False, buy=False):
    calls = []
    position = SimpleNamespace(avg_px_open=avg_px_open, is_long=True) if (long and record) else None
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=6.604),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        bollinger=SimpleNamespace(initialized=True), _rsi=50.0,
        _exit_pending=False, _exit_orders_active=False, _entry_exit_eligible=False,
        _buy_signal=buy, _sell_signal=False,
        _update_indicators=lambda bar: None,
        _open_long_position=lambda: position,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda bar: calls.append(("enter",)),
        _submit_exit_orders=lambda p: calls.append(("exit_orders",)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def _bar(low):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low))


def test_stop_loss_from_average_fill_closes_reduce_only_and_latches():
    stub, calls = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(93.5))
    assert calls == []
    CLS.on_bar(stub, _bar(93.396))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # Fresh instance: no armed exit orders or latch; the bar check still protects it.
    stub, calls = _bar_stub(long=True, avg_px_open=200.0)
    assert stub._exit_orders_active is False
    CLS.on_bar(stub, _bar(186.8))
    assert calls == []
    CLS.on_bar(stub, _bar(186.79))
    assert ("close", INSTRUMENT, True) in calls


def test_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, record=False)
    CLS.on_bar(stub, _bar(99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, buy=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar(99.0))
    assert stub._exit_pending is True and ("enter",) not in calls
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _bar(99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter",)


def test_no_entry_while_position_open():
    stub, calls = _bar_stub(long=True, avg_px_open=100.0, buy=True)
    CLS.on_bar(stub, _bar(99.0))
    assert ("enter",) not in calls


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.max_total_exposure_fraction == 1.0
    assert "allocation_pct" not in preset["strategy"]
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
