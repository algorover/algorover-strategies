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

from strategies.fifteen_minute_price_channel_breakout import strategy as strategy_module
from strategies.fifteen_minute_price_channel_breakout.strategy import FifteenMinutePriceChannelBreakoutStrategy, FifteenMinutePriceChannelBreakoutStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "fifteen-minute-price-channel-breakout"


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
        result = FifteenMinutePriceChannelBreakoutStrategy._qty(stub, 100.0)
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
    return FifteenMinutePriceChannelBreakoutStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"session_hour": 24}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FifteenMinutePriceChannelBreakoutStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FifteenMinutePriceChannelBreakoutStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.001223)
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

def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None, channel=(110.0, 90.0)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), channel_high=channel[0], channel_low=channel[1],
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _capture_channel=lambda bar: None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(FifteenMinutePriceChannelBreakoutStrategy, name), stub))
    return stub, calls, state


def _on_bar(stub, high, low, close):
    FifteenMinutePriceChannelBreakoutStrategy.on_bar(stub, _market_bar(high, low, close))


def test_flat_breakout_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    _on_bar(stub, 112.0, 100.0, 111.0)
    assert calls == [("enter", OrderSide.BUY, 111.0)]
    stub2, calls2, _ = _bar_stub()
    _on_bar(stub2, 100.0, 88.0, 89.0)
    assert calls2 == [("enter", OrderSide.SELL, 89.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, avg_px_open=108.0)
    _on_bar(stub, 112.0, 107.0, 111.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 111.0)
    state["positions"] = []
    FifteenMinutePriceChannelBreakoutStrategy.on_position_closed(
        stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 111.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=108.0)
    _on_bar(stub, 112.0, 107.0, 111.0)
    FifteenMinutePriceChannelBreakoutStrategy.on_position_closed(
        stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, avg_px_open=108.0)
    _on_bar(stub2, 112.0, 107.0, 111.0)
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    FifteenMinutePriceChannelBreakoutStrategy.on_position_closed(
        stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _on_bar(stub, 101.0, 95.01, 100.0)
    assert calls == []
    _on_bar(stub, 101.0, 95.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _on_bar(stub, 104.99, 99.0, 100.0)
    assert calls == []
    _on_bar(stub, 105.0, 99.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_open_position_rebuilds_stop_from_average_entry():
    # Fresh instance state (no recorded stop) with a cached open position.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, channel=(None, None))
    _on_bar(stub, 200.0, 189.0, 195.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[], channel=(None, None))
    _on_bar(stub2, 101.0, 99.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls2 and stub2._exit_pending


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _on_bar(stub, 112.0, 100.0, 111.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _on_bar(stub, 112.0, 100.0, 111.0)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 111.0)


def test_same_side_or_inside_channel_does_not_trade():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=108.0)
    _on_bar(stub, 112.0, 107.0, 111.0)
    stub2, calls2, _ = _bar_stub()
    _on_bar(stub2, 105.0, 95.0, 100.0)
    assert calls == [] and calls2 == []
