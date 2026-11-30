"""Strategy Refactor V3 contract tests: managed sizing, exposure gate, preset and manifest."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ehlers_ultimate_smoother import strategy as strategy_module
from strategies.ehlers_ultimate_smoother.strategy import EhlersUltimateSmoother
from strategies.ehlers_ultimate_smoother.strategy import EhlersUltimateSmootherConfig

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = EhlersUltimateSmoother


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
        result = Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    low = cfg["leverage"]
    one = _size(_sizing_stub(max_equivalent_leverage=2 * low))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2 * low, max_equivalent_leverage=2 * low))
    _event(capsys)
    expected = cfg["initial_capital"] * low * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    return EhlersUltimateSmootherConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.97}, {"max_total_exposure_fraction": 1.5}, {"atr_stop_multiple": 0.05}, {"smoothing_period": 3}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("atr_stop_multiple",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour: entries only when flat, ATR stop / reverse / timer exits latch -------------
from types import MethodType

from nautilus_trader.model.enums import OrderSide

INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, stop_price=0.0, hold_bars=0):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "record": True}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, max_hold_bars=5,
                               atr_stop_multiple=2.0, smoothing_period=4),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        previous_slope=0.0, _smooth=[0.0] * 10, _prices=[0.0] * 10,
        ema=SimpleNamespace(initialized=True, value=100.0),
        atr=SimpleNamespace(initialized=True, value=1.0),
        stop_price=stop_price, hold_bars=hold_bars, _exit_pending=False,
        _update=lambda bar: 1.0,
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [object()] if (state["long"] or state["short"]) and state["record"] else [])),
        _pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, close: calls.append(("enter", side, close)),
    )
    stub._latch_exit = MethodType(Strategy._latch_exit, stub)
    stub._has_protection = MethodType(Strategy._has_protection, stub)
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _on_bar(stub, bar, direction):
    with patch.object(strategy_module, "smoother_direction", return_value=direction):
        Strategy.on_bar(stub, bar)


def test_flat_signal_enters_and_open_position_does_not_pyramid():
    stub, calls, _ = _bar_stub()
    _on_bar(stub, _bar(101.0, 99.0, 100.0), "LONG")
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, stop_price=90.0)
    _on_bar(stub2, _bar(101.0, 99.0, 100.0), "LONG")
    assert calls2 == [] and stub2.hold_bars == 1


def test_stop_cancels_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, stop_price=95.0)
    _on_bar(stub, _bar(101.0, 95.01, 96.0), None)
    assert calls == []
    _on_bar(stub, _bar(101.0, 95.0, 96.0), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.stop_price == 0.0
    state["long"], state["pending"] = False, True
    _on_bar(stub, _bar(101.0, 99.0, 100.0), "LONG")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _on_bar(stub, _bar(101.0, 99.0, 100.0), "LONG")
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_short_stop_and_opposite_signal_close_without_opening():
    stub, calls, _ = _bar_stub(short=True, stop_price=105.0)
    _on_bar(stub, _bar(105.0, 99.0, 100.0), None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, stop_price=200.0)
    _on_bar(stub2, _bar(101.0, 99.0, 100.0), "LONG")
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not [c for c in calls2 if c[0] == "enter"]


def test_position_without_stop_level_and_timer_expiry_close():
    stub, calls, _ = _bar_stub(long=True, stop_price=0.0)
    _on_bar(stub, _bar(101.0, 99.0, 100.0), None)
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(long=True, stop_price=50.0, hold_bars=4)
    _on_bar(stub2, _bar(101.0, 99.0, 100.0), None)
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_latches_before_warmup_and_pending_gates_and_on_reset_clears():
    stub, calls, state = _bar_stub(long=True, stop_price=0.0, pending=True)
    stub.ema = SimpleNamespace(initialized=False, value=0.0)  # warm-up after restart
    stub.previous_slope = None
    _on_bar(stub, _bar(101.0, 99.0, 100.0), "LONG")
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"], state["pending"] = False, False
    _on_bar(stub, _bar(101.0, 99.0, 100.0), "LONG")
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    orphan, orphan_calls, orphan_state = _bar_stub(short=True, stop_price=105.0)
    orphan_state["record"] = False  # net position without a strategy position record
    _on_bar(orphan, _bar(101.0, 99.0, 100.0), None)
    assert orphan_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    strategy = Strategy(_config())
    strategy.stop_price, strategy.hold_bars, strategy._exit_pending = 95.0, 3, True
    strategy.on_reset()
    assert (strategy.stop_price, strategy.hold_bars, strategy._exit_pending) == (0.0, 0, False)
    assert strategy.previous_slope is None and not strategy.atr.initialized


def test_rejected_sizing_submits_nothing_and_keeps_stop_unset():
    submitted = []
    stub = SimpleNamespace(
        instrument=SimpleNamespace(id=INSTRUMENT), stop_price=0.0, hold_bars=3,
        atr=SimpleNamespace(value=1.0), config=SimpleNamespace(atr_stop_multiple=2.0),
        _quantity=lambda price: None, submit_order=submitted.append,
    )
    Strategy._enter(stub, OrderSide.BUY, 100.0)
    assert submitted == [] and stub.stop_price == 0.0
