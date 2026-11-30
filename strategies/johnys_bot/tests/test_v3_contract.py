"""Strategy Refactor V3 contract tests (managed sizing, reversal, bracket stop latch)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.johnys_bot import strategy as strategy_module
from strategies.johnys_bot.strategy import (
    JohnysBotStrategy,
    JohnysBotStrategyConfig,
)

CLS = JohnysBotStrategy
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "johnys-bot"
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    return JohnysBotStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
    {"leverage": 0.5},
    {"stop_loss": 0.0005},
    {"stop_loss": 1.0},
    {"take_profit": 1.0},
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
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0 * 63924.6)
    assert "quantity" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _stub(*, long=False, short=False, pending=False, signal=0, avg_px_open=100.0,
          open_positions=None, intended=(0, None)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit=0.015, stop_loss=0.072),
        engine=SimpleNamespace(update=lambda *args: signal),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        intended_side=intended[0], intended_entry=intended[1],
        _has_pending=lambda: state["pending"],
        _qty=lambda price: 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_is_flat", "_rebuild_bracket", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _bar(open_, high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(open=value(open_), high=value(high), low=value(low), close=value(close),
                           volume=value(1.0))


def _run(stub, bar):
    CLS._process_bar(stub, bar, allow_orders=True)


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path_and_anchors_bracket():
    stub, calls, _ = _stub(signal=-1)
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 1.0)]
    assert (stub.intended_side, stub.intended_entry) == (-1, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=1, intended=(1, 100.0))
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    assert calls == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, signal=1, intended=(-1, 100.0))
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 100.0)
    state["positions"], state["short"] = [], False
    CLS.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 1.0)
    assert (stub.intended_side, stub.intended_entry) == (1, 100.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, signal=-1, intended=(1, 100.0))
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True, signal=-1, intended=(1, 100.0))
    _run(stub2, _bar(100.0, 100.5, 99.5, 100.0))
    state2["positions"], state2["pending"] = [], True
    CLS.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_take_profit_closes_reduce_only_without_latch():
    stub, calls, _ = _stub(long=True, intended=(1, 100.0))
    _run(stub, _bar(100.0, 101.5, 99.5, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._exit_pending is False and stub.intended_entry is None


def test_stop_cancels_closes_and_latches_without_reversal():
    stub, calls, _ = _stub(long=True, signal=-1, intended=(1, 100.0))
    _run(stub, _bar(100.0, 100.5, 92.8, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_boundary():
    stub, calls, _ = _stub(short=True, intended=(-1, 100.0))
    _run(stub, _bar(100.0, 107.19, 99.5, 100.0))
    assert calls == []
    _run(stub, _bar(100.0, 107.2, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_with_record_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _run(stub, _bar(200.0, 201.0, 185.7, 190.0))
    assert calls == [] and (stub.intended_side, stub.intended_entry) == (1, 200.0)
    _run(stub, _bar(190.0, 191.0, 185.6, 186.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(signal=1, pending=True)
    stub._exit_pending = True
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(100.0, 100.5, 99.5, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 1.0)
