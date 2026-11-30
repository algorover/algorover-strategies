"""Strategy Refactor V3 contract tests (managed sizing, flip, loss exit, latch)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.htf_candle_range_breakout_bracket_flip import strategy as strategy_module
from strategies.htf_candle_range_breakout_bracket_flip.strategy import HtfCandleRangeBreakoutBracketFlip, HtfCandleRangeBreakoutBracketFlipConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "htf-candle-range-breakout-bracket-flip"
INSTRUMENT = "INSTR"
STOP = None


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
        result = HtfCandleRangeBreakoutBracketFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    frac = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 1.0 * frac / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(100000.0 * 2.0 * frac / (100.0 * 2.0), abs=0.01)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=(90.0 if long else 110.0) if (long or short) else 0.0,
        _take_profit_price=(110.0 if long else 90.0) if (long or short) else 0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_act", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(HtfCandleRangeBreakoutBracketFlip, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _stub()
    stub._act(OrderSide.SELL, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    stub._act(OrderSide.BUY, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    stub.on_position_closed(_closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True)
    stub._act(OrderSide.SELL, _bar(101.0, 99.0, 100.0))
    stub.on_position_closed(_closed())  # position record still open
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True)
    stub2._act(OrderSide.SELL, _bar(101.0, 99.0, 100.0))
    state2["positions"], state2["pending"] = [], True
    stub2.on_position_closed(_closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_bracket_touch_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True)
    stub._stop_price, stub._take_profit_price = 90.0, 110.0
    stub._act(None, _bar(109.99, 90.01, 100.0))
    assert calls == []
    stub._act(OrderSide.SELL, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_bracket_uses_high_for_stop_and_low_for_target():
    stub, calls, _ = _stub(short=True)
    stub._stop_price, stub._take_profit_price = 110.0, 90.0
    stub._act(None, _bar(109.99, 90.01, 100.0))
    assert calls == []
    stub._act(None, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_bracket_state_or_record_closes_via_latch():
    stub, calls, _ = _stub(long=True)  # position record exists, structural stop lost
    stub._stop_price = stub._take_profit_price = 0.0
    stub._act(None, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    stub2._stop_price, stub2._take_profit_price = 90.0, 110.0
    stub2._act(OrderSide.BUY, _bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_position_closed_clears_brackets_and_entry_sets_snapshot_levels():
    stub, _, state = _stub(long=True)
    stub._stop_price, stub._take_profit_price = 90.0, 110.0
    state["positions"], state["long"] = [], False
    stub.on_position_closed(_closed())
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0
    entry = SimpleNamespace(config=SimpleNamespace(instrument_id=INSTRUMENT), _entry_levels=(95.0, 120.0),
                            _stop_price=0.0, _take_profit_price=0.0, _qty=lambda price: 1.0,
                            submit_order=lambda order: None,
                            order_factory=SimpleNamespace(market=lambda **kw: kw))
    assert HtfCandleRangeBreakoutBracketFlip._enter(entry, OrderSide.BUY, 100.0) is True
    assert (entry._stop_price, entry._take_profit_price) == (95.0, 120.0)
    entry._qty = lambda price: None
    entry._entry_levels = (1.0, 2.0)
    assert HtfCandleRangeBreakoutBracketFlip._enter(entry, OrderSide.BUY, 100.0) is False
    assert (entry._stop_price, entry._take_profit_price) == (95.0, 120.0)
def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    stub._act(OrderSide.BUY, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._act(OrderSide.BUY, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_or_pending_signal_does_not_trade():
    stub, calls, _ = _stub(long=True)
    stub._act(OrderSide.BUY, _bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _stub(pending=True)
    stub2._act(OrderSide.SELL, _bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HtfCandleRangeBreakoutBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_multiplier": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HtfCandleRangeBreakoutBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HtfCandleRangeBreakoutBracketFlip(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venue = preset["backtest"]["venues"]["BINANCE"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for other in variant["venues"].values():
            assert other.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_multiplier"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
