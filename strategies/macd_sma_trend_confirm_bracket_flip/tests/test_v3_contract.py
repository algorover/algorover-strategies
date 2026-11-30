"""Strategy Refactor V3 contract tests for macd_sma_trend_confirm_bracket_flip."""

LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_pct",)
INVALID_OVERRIDES = [{"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.macd_sma_trend_confirm_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdSmaTrendConfirmBracketFlip
CFG = strategy_module.MacdSmaTrendConfirmBracketFlipConfig
SLUG = "macd-sma-trend-confirm-bracket-flip"
SIZER = "_qty"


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
        result = getattr(CLS, SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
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
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    for key, value in list(cfg.items()):
        if key.endswith("instrument_id"):
            cfg[key] = InstrumentId.from_str(value)
        elif key.endswith("bar_type"):
            cfg[key] = BarType.from_str(value)
    return CFG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", INVALID_OVERRIDES)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def _value(v):
    return SimpleNamespace(as_double=lambda: v)



INSTR = "ETHUSDT-PERP.BINANCE"
PRESET = _preset()["strategy"]
SL = PRESET["stop_loss_pct"]
TP = PRESET["take_profit_pct"]
BUY = {"buy": True, "sell": False}
SELL = {"buy": False, "sell": True}
NONE = {"buy": False, "sell": False}
BOUND = ("_latch_exit", "_reverse", "_try_deferred_entry", "_is_in_position", "on_position_closed",
         "on_order_canceled", "_open_positions", "_rebuild_brackets", "_set_brackets", "_bracket_hit",
         "_clear_brackets")


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending,
             "signals": NONE if signals is None else signals}

    def advance(bar, trade):
        calls.append(("advance", trade))
        return state["signals"] if trade else None

    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(**{**PRESET, "instrument_id": INSTR, "bar_type": "BAR"}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=0.0, _take_profit_price=0.0,
        _advance=advance,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type="BAR", high=_value(high), low=_value(low), close=_value(close))


def _orders(calls):
    return [c for c in calls if c[0] != "advance"]


def _go_flat(state):
    state.update(long=False, short=False, positions=[])


def test_signal_enters_from_flat():
    stub, calls, _ = _bar_stub(signals=BUY)
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(signals=SELL)
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_entry_sets_brackets_from_signal_close():
    stub = SimpleNamespace(config=SimpleNamespace(**{**PRESET, "instrument_id": INSTR}),
                           _stop_price=0.0, _take_profit_price=0.0, submitted=[])
    stub._qty = lambda price: 1.5
    stub.order_factory = SimpleNamespace(market=lambda **kw: kw)
    stub.submit_order = stub.submitted.append
    stub._set_brackets = MethodType(CLS._set_brackets, stub)
    CLS._enter(stub, OrderSide.SELL, 200.0)
    assert stub.submitted[0]["quantity"] == 1.5
    assert stub._stop_price == pytest.approx(200.0 * (1 + SL / 100))
    assert stub._take_profit_price == pytest.approx(200.0 * (1 - TP / 100))


def test_flip_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _bar_stub(short=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("close", INSTR, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    stub.on_position_closed(None)
    assert not [c for c in calls if c[0] == "enter"]
    _go_flat(state)
    state["pending"] = True
    stub.on_order_canceled(None)
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_position_closed(None)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_restart_rebuilds_brackets_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    stop = 200.0 * (1 - SL / 100)
    CLS.on_bar(stub, _market_bar(200.5, stop + 0.01, 200.0))
    assert _orders(calls) == []
    assert stub._stop_price == pytest.approx(stop)
    assert stub._take_profit_price == pytest.approx(200.0 * (1 + TP / 100))
    CLS.on_bar(stub, _market_bar(200.5, stop, 199.0))
    assert _orders(calls) == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True and ("advance", False) in calls


def test_short_stop_and_take_profit_latch_without_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, signals=BUY)
    CLS.on_bar(stub, _market_bar(100.0 * (1 + SL / 100), 99.9, 100.5))
    assert _orders(calls) == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._deferred_entry is None and ("advance", True) not in calls
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, signals=SELL)
    CLS.on_bar(stub, _market_bar(100.0 * (1 + TP / 100), 99.9, 101.0))
    assert _orders(calls) == [("cancel", INSTR), ("close", INSTR, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and _orders(calls) == [("cancel", INSTR)]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and _orders(calls)[-1] == ("enter", OrderSide.BUY, 100.0)
