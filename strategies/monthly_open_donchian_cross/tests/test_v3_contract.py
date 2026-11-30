"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.monthly_open_donchian_cross import MonthlyOpenDonchianCross, MonthlyOpenDonchianCrossConfig
from strategies.monthly_open_donchian_cross import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
STRATEGY_CLS = MonthlyOpenDonchianCross
SIZING = "_qty"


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}
    submits = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "submit_order"]
    assert submits


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MonthlyOpenDonchianCrossConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"partial_exit_fraction": 1.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ---------------------------------------------------------------------

from collections import deque
from types import MethodType

from nautilus_trader.model.enums import OrderSide

INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _stub(*, long=False, short=False, pending=False, prior_close=99.0, avg=100.0, record=True,
          tp=None):
    calls = []
    book = {"long": long, "short": short, "pending": pending,
            "positions": [SimpleNamespace(avg_px_open=avg)] if (long or short) and record else []}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, channel_length=2, take_profit_pct=15.0,
                               stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"],
                                  is_net_short=lambda i: book["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"]),
        _monthly_opens=deque([100.0, 100.0], maxlen=2), _current_month=(2024, 1),
        _monthly_open=100.0, _prev_close=prior_close, _prev_xxx=100.0, _xxx=100.0,
        _take_profit_price=tp, _partial_taken=False,
        _exit_pending=False, _deferred_entry=None,
        _month_key=lambda ts: (2024, 1),
        _has_pending=lambda: book["pending"],
        _partial_close=lambda: calls.append(("partial",)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"])),
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_enter", "_stop_hit", "_average_entry"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def _bar(close, high=None, low=None):
    high = close + 1.0 if high is None else high
    low = close - 1.0 if low is None else low
    return SimpleNamespace(open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=0)


def _run(stub, bar):
    return STRATEGY_CLS._advance(stub, bar, trade=True)


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_crossover_enters_long_with_take_profit_from_level():
    stub, calls, _ = _stub()
    assert _run(stub, _bar(101.0)) == 100.0
    assert calls == [("size", 101.0), ("submit", OrderSide.BUY)]
    assert stub._take_profit_price == pytest.approx(115.0)


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, book = _stub(short=True)
    _run(stub, _bar(101.0))
    assert calls == [("close", INSTRUMENT, True)]
    STRATEGY_CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "submit"]
    stub, calls, book = _stub(short=True)
    _run(stub, _bar(101.0))
    book["short"], book["positions"] = False, []
    STRATEGY_CLS.on_position_closed(stub, _closed())
    assert calls[-1] == ("submit", OrderSide.BUY)


def test_reversal_not_opened_while_order_pending():
    stub, calls, book = _stub(long=True, prior_close=101.0)
    _run(stub, _bar(99.0))
    assert calls == [("close", INSTRUMENT, True)]
    book["long"], book["positions"], book["pending"] = False, [], True
    STRATEGY_CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "submit"]


def test_partial_take_profit_uses_reduce_only_partial_close():
    stub, calls, _ = _stub(long=True, prior_close=101.0, tp=105.0)
    _run(stub, _bar(106.0))
    assert calls == [("partial",)]


def test_stop_boundary_and_latch_until_flat():
    stub, calls, book = _stub(long=True, prior_close=95.0)
    _run(stub, _bar(95.5, high=96.0, low=90.01))
    assert calls == []
    _run(stub, _bar(95.5, high=96.0, low=90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    book["long"], book["positions"], book["pending"] = False, [], True
    stub._prev_close = 99.0
    _run(stub, _bar(101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    book["pending"] = False
    stub._prev_close, stub._prev_xxx = 99.0, 100.0
    _run(stub, _bar(101.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)
    stub, calls, _ = _stub(short=True, prior_close=101.0)
    _run(stub, _bar(105.0, high=110.0, low=104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_strategy_record_is_closed_through_latch():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, _bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_sizing_rejection_submits_nothing():
    submitted = []
    stub = SimpleNamespace(_qty=lambda price: None, submit_order=submitted.append,
                           _take_profit_price=None, _partial_taken=False)
    STRATEGY_CLS._enter(stub, OrderSide.BUY, 100.0, 115.0)
    assert submitted == [] and stub._take_profit_price is None
