"""Strategy Refactor V3 contract tests (managed sizing, reversal, loss exit, exit latch)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.joker_trailing_take_profit import strategy as strategy_module
from strategies.joker_trailing_take_profit.strategy import (
    JokerTrailingTakeProfit,
    JokerTrailingTakeProfitConfig,
)

CLS = JokerTrailingTakeProfit
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "joker-trailing-take-profit"
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = CLS._quantity(stub, 100.0)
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
    base = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(base, abs=0.01)
    assert float(two) == pytest.approx(2 * base, abs=0.01)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return JokerTrailingTakeProfitConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _stub(*, long=False, short=False, pending=False, cross=None, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    previous = {"up": (1.0, 2.0), "down": (3.0, 2.0), None: (3.0, 2.0)}[cross]
    fast = 1.0 if cross == "down" else 3.0
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               long_take_profit_pct=0.005, short_take_profit_pct=0.005,
                               enable_trailing=False, trailing_take_profit_pct=0.0001),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        fast_ma=SimpleNamespace(initialized=True, value=fast),
        slow_ma=SimpleNamespace(initialized=True, value=2.0),
        _exit_pending=False, _deferred_entry=None, _take_profit_price=0.0, _trailing_extreme=0.0,
        _update_averages=lambda close: previous,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_position_side", "_reverse_or_enter",
                 "_set_exit_state", "_clear_exit_state", "_take_profit_hit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close))


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_cross_enters_through_sizing_path_with_take_profit_state():
    stub, calls, _ = _stub(cross="down")
    CLS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    assert stub._take_profit_price == pytest.approx(99.5)


def test_same_side_cross_does_not_add():
    stub, calls, _ = _stub(long=True, cross="up")
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    assert calls == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, cross="up")
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    CLS.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._take_profit_price == pytest.approx(100.5)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, cross="down")
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True, cross="down")
    CLS.on_bar(stub2, _bar(100.1, 99.9, 100.0))
    state2["positions"], state2["pending"] = [], True
    CLS.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_source_take_profit_still_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub._set_exit_state(OrderSide.BUY, 100.0)
    CLS.on_bar(stub, _bar(100.6, 99.9, 100.4))
    assert calls == [("close", INSTRUMENT, True)]


def test_long_stop_uses_actual_average_entry_boundary_and_latches():
    stub, calls, _ = _stub(long=True, cross="down", avg_px_open=100.0)
    CLS.on_bar(stub, _bar(100.1, 95.01, 96.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, cross="down", avg_px_open=100.0)
    CLS.on_bar(stub, _bar(100.1, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(104.99, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _bar(201.0, 190.01, 195.0))
    assert calls == []
    CLS.on_bar(stub, _bar(201.0, 190.0, 195.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(cross="up", pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
