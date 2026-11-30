"""Strategy Refactor V3 managed-runtime contract tests for triple_ema_trailing_stop."""

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_ema_trailing_stop import strategy as strategy_module
from strategies.triple_ema_trailing_stop.strategy import TripleEmaTrailingStop as Strategy
from strategies.triple_ema_trailing_stop.strategy import TripleEmaTrailingStopConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "triple-ema-trailing-stop"
INSTRUMENT = InstrumentId.from_str("HYPEUSDT-PERP.BINANCE")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return Config(**values)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Strategy._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_preset_loads_and_matches_manifest():
    preset = _preset()
    Strategy(_config())
    strategy = preset["strategy"]
    manifest = _manifest()
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_ticks', 'trailing_stop_ticks'):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["benchmark_directionality"] == "long_short"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.9, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_ticks': 0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(bar_type, *, open_=None, high, low, close, ts=0):
    return SimpleNamespace(bar_type=bar_type, open=_price(close if open_ is None else open_),
                           high=_price(high), low=_price(low), close=_price(close),
                           ts_event=ts, ts_init=ts)


BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _stub(*, long=False, short=False, pending=False, avg=100.0, positions=None, signal=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
             if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_ticks=100,
                               trailing_stop_ticks=130, buffer_ticks=15),
        _tick_denominator=100000.0,
        _previous_fast=1.0, _previous_middle=1.0, _previous_close=1.0,
        _start_price=None, _stop_price=None, _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _has_pending_orders=lambda: state["pending"],
        _enter=lambda side, close: calls.append(("enter", side, close)),
        _update_indicators=lambda bar: (1.0, 1.0, 1.0, bar.close.as_double(), True),
    )
    for name in ("_latch_exit", "_apply_stop", "_enter_or_reverse", "_is_flat",
                 "_average_entry_price"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    patcher = patch.object(strategy_module, "_entry_direction", return_value=signal)
    patcher.start()
    return stub, calls, state, patcher


def _run(stub, close):
    Strategy.on_bar(stub, _bar(BAR, high=close, low=close, close=close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state, p = _stub(long=True, signal=OrderSide.SELL)
    stub._start_price, stub._stop_price = 90.0, 80.0
    try:
        _run(stub, 100.0)
    finally:
        p.stop()
    assert calls == [("close", True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    state["pending"] = True
    state["long"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._deferred_entry is None


def test_stop_hit_cancels_and_closes_reduce_only_through_latch():
    stub, calls, state, p = _stub(long=True, signal=OrderSide.SELL)
    stub._start_price, stub._stop_price = 100.0, 99.0
    try:
        _run(stub, 98.5)
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_rebuilds_stop_from_average_fill():
    stub, calls, state, p = _stub(short=True, avg=100.0)
    try:
        _run(stub, 100.0005)
        assert calls == []
        assert stub._stop_price == pytest.approx(100.001)
        _run(stub, 100.001)
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]


def test_position_without_average_price_is_latch_closed():
    stub, calls, state, p = _stub(long=True, positions=[])
    try:
        _run(stub, 100.0)
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state, p = _stub(pending=True, signal=OrderSide.BUY)
    stub._exit_pending = True
    try:
        _run(stub, 100.0)
        assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
        state["pending"] = False
        _run(stub, 100.0)
    finally:
        p.stop()
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, state, p = _stub(long=True, signal=OrderSide.BUY)
    stub._start_price, stub._stop_price = 90.0, 80.0
    try:
        _run(stub, 100.0)
    finally:
        p.stop()
    assert calls == []
