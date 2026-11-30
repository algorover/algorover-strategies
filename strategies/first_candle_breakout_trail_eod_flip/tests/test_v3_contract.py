"""Strategy Refactor V3 contract tests: managed sizing, exposure cap, loss exit and latch."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.first_candle_breakout_trail_eod_flip import strategy as strategy_module
from strategies.first_candle_breakout_trail_eod_flip.strategy import FirstCandleBreakoutTrailEodFlip, FirstCandleBreakoutTrailEodFlipConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "first-candle-breakout-trail-eod-flip"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


INSTRUMENT = _preset()["strategy"]["instrument_id"]
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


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
        result = FirstCandleBreakoutTrailEodFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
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
    return FirstCandleBreakoutTrailEodFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}, {"trail_stop_multiplier": 0.001}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FirstCandleBreakoutTrailEodFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FirstCandleBreakoutTrailEodFlip(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name or "loss" in name:
            if definition["value_type"] in ("number", "integer"):
                assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, *, open_=None, ts=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close if open_ is None else open_), ts_event=ts, ts_init=ts)

from datetime import datetime, timezone


def _ts(hour, minute, day=2):
    return int(datetime(2026, 1, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1e9)


def _stub(*, long=False, short=False, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        _session_date=None, _first_high=None, _first_low=None, _trade_taken=False,
        _trade_direction=0, _exit_pending=False, _trail_stop=0.0, _trail_distance=0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_advance", "_latch_exit", "_reset_day_state"):
        setattr(stub, name, MethodType(getattr(FirstCandleBreakoutTrailEodFlip, name), stub))
    return stub, calls, state


def _feed(stub, hour, minute, high, low, close, day=2):
    stub._advance(_market_bar(high, low, close, ts=_ts(hour, minute, day)), trade=True)


def _opened_long():
    stub, calls, state = _stub()
    _feed(stub, 9, 15, 110.0, 100.0, 105.0)   # range 10 -> trail distance 15
    _feed(stub, 10, 0, 112.0, 108.0, 111.0)
    assert calls == [("enter", OrderSide.BUY, 111.0)] and stub._trail_stop == 96.0
    state["long"] = True
    return stub, calls, state


def test_trailing_stop_ratchets_and_latches_reduce_only_close():
    stub, calls, state = _opened_long()
    _feed(stub, 10, 1, 121.0, 118.0, 120.0)
    assert stub._trail_stop == 105.0 and len(calls) == 1
    _feed(stub, 10, 2, 110.0, 104.0, 105.0)
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    _feed(stub, 10, 3, 130.0, 125.0, 126.0)
    assert stub._exit_pending is False
    assert [c for c in calls if c[0] == "enter"] == [("enter", OrderSide.BUY, 111.0)]


def test_short_trailing_stop_from_entry():
    stub, calls, state = _stub()
    _feed(stub, 9, 15, 110.0, 100.0, 105.0)
    _feed(stub, 10, 0, 100.0, 97.0, 98.0)
    assert calls == [("enter", OrderSide.SELL, 98.0)] and stub._trail_stop == 113.0
    state["short"] = True
    _feed(stub, 10, 1, 112.0, 110.0, 112.9)
    assert len(calls) == 1
    _feed(stub, 10, 2, 113.5, 110.0, 113.0)
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_eod_close_uses_latch():
    stub, calls, state = _opened_long()
    _feed(stub, 15, 30, 112.0, 110.0, 111.0)
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_with_open_position_and_no_trade_state_is_closed():
    stub, calls, _ = _stub(short=True)
    _feed(stub, 11, 0, 101.0, 99.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True)
    _feed(stub2, 9, 15, 110.0, 100.0, 105.0)
    assert ("close", INSTRUMENT, True) in calls2 and stub2._exit_pending


def test_zero_range_first_candle_does_not_enter():
    stub, calls, _ = _stub()
    _feed(stub, 9, 15, 100.0, 100.0, 100.0)
    _feed(stub, 10, 0, 112.0, 108.0, 111.0)
    assert calls == []


def test_no_entry_while_pending():
    stub, calls, _ = _stub(pending=True)
    _feed(stub, 9, 15, 110.0, 100.0, 105.0)
    _feed(stub, 10, 0, 112.0, 108.0, 111.0)
    assert calls == []
