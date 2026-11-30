"""Strategy Refactor V3 package tests for Piranha."""
from strategies.piranha.strategy import Piranha, PiranhaConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.piranha import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = Piranha._qty(stub, 100.0)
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
    return PiranhaConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Piranha(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"roe_leverage": 0.5}, {"stop_loss_roe_pct": 0.05}, {"stop_loss_roe_pct": 400.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Piranha(_config(**overrides))


INSTRUMENT = "ETHUSDT-PERP.BINANCE"


class _Px:
    def __init__(self, value):
        self._value = value

    def as_double(self):
        return self._value


def _mbar(bar_type, high, low, close, open_=None, ts=0, volume=10.0):
    return SimpleNamespace(bar_type=bar_type, ts_event=ts, ts_init=ts,
                           open=_Px(close if open_ is None else open_), high=_Px(high),
                           low=_Px(low), close=_Px(close), volume=_Px(volume))


def test_every_self_method_call_resolves():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
              and n.func.value.id == "self"}
    assert called and not [name for name in called if not hasattr(Piranha, name)]


def test_research_preset_loads():
    research = json.loads((PACKAGE / "configs/research.json").read_text())["strategy"]
    research["instrument_id"] = InstrumentId.from_str(research["instrument_id"])
    research["bar_type"] = BarType.from_str(research["bar_type"])
    assert Piranha(PiranhaConfig(**research)).config.roe_leverage == 4.0


def _stub(*, flat=False, pending=False, entry_price=100.0, side=OrderSide.BUY, avg=100.0):
    calls = []
    state = {"flat": flat, "pending": pending}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_roe_pct=18.0, max_hold_hours=24),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg)] if avg else []),
        log=SimpleNamespace(info=lambda msg: None),
        id="PIRANHA-TEST", _exit_pending=False, _entry_price=entry_price, _entry_side=side,
        _entry_leverage=4.0,
        _entry_ns=0, _peak_roe_pct=0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_position_roe_pct", "_average_entry_price", "_close_position", "_continue_exit",
                 "_clear_entry_state"):
        setattr(stub, name, MethodType(getattr(Piranha, name), stub))
    return stub, calls, state


def test_roe_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, _ = _stub(entry_price=90.0, avg=100.0)
    Piranha._manage_open_position(stub, _mbar(None, 100.0, 95.6, 95.6), None)
    assert calls == []
    Piranha._manage_open_position(stub, _mbar(None, 100.0, 95.5, 95.5), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_price is None


def test_unknown_entry_state_closes_through_latch():
    stub, calls, _ = _stub(entry_price=None, side=None)
    Piranha._manage_open_position(stub, _mbar(None, 101.0, 99.0, 100.0), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub()
    stub._exit_pending = True
    assert Piranha._continue_exit(stub) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["flat"], state["pending"] = True, True
    assert Piranha._continue_exit(stub) is True and stub._exit_pending is True
    state["pending"] = False
    assert Piranha._continue_exit(stub) is False and stub._exit_pending is False


def test_opposite_thesis_closes_without_reversal():
    stub, calls, _ = _stub()
    Piranha._manage_open_position(stub, _mbar(None, 101.0, 99.0, 100.2), {"direction": "SHORT"})
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
