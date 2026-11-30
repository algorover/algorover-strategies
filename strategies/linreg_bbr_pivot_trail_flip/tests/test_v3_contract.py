"""Strategy Refactor V3 contract tests for linreg_bbr_pivot_trail_flip."""

LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ('stop_loss_pct',)
INVALID_OVERRIDES = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5, 'order_fraction': 1.2}, {'stop_loss_pct': 0.0005}, {'stop_loss_pct': 100.0}, {'leverage': 0.5}]


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.linreg_bbr_pivot_trail_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.LinregBbrPivotTrailFlip
CFG = strategy_module.LinregBbrPivotTrailFlipConfig
SLUG = "linreg-bbr-pivot-trail-flip"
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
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

INSTR = "BTCUSDT-PERP.BINANCE"


def _bar_stub(*, long=False, short=False, pending=False, state=None, prev=(0.0, 0.0),
              avg_px_open=100.0, open_positions=None, entry=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTR}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _prev_pintaverde=prev[0], _prev_pintarojo=prev[1],
        _entry_price=entry, _stop_price=0.0, _trail_active=False, _extreme_price=0.0,
        _has_pending=lambda: pending,
        _advance=lambda bar, trade: state,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda side, price, high, low: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_open_or_defer", "on_position_closed", "_trail_exit",
                 "_reset_trade"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, box


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type="BAR", high=_value(high), low=_value(low), close=_value(close),
                           open=_value(close), volume=_value(1.0), ts_event=0)


BUY = {"pintaverde": 1.0, "pintarojo": 0.0}
SELL = {"pintaverde": 0.0, "pintarojo": 1.0}


def test_buy_pivot_enters_when_flat():
    stub, calls, _ = _bar_stub(state=BUY)
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, box = _bar_stub(short=True, state=BUY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert calls == [("close", INSTR, True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    box["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTR))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, state=SELL)
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTR))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, box2 = _bar_stub(long=True, state=SELL)
    CLS.on_bar(stub2, _market_bar(100.01, 99.99, 100.0))
    box2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTR))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_restart_rebuilds_stop_from_average_entry_and_exits_on_breach():
    sl = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, state=None)
    CLS.on_bar(stub, _market_bar(100.01, 100.0 * (1 - sl / 100) + 0.001, 100.0))
    assert calls == [] and stub._entry_price == 100.0
    assert stub._stop_price == pytest.approx(100.0 * (1 - sl / 100))
    CLS.on_bar(stub, _market_bar(100.01, 100.0 * (1 - sl / 100), 100.0))
    assert calls == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True and stub._entry_price == 0.0


def test_short_restart_stop_does_not_fire_from_zero_extreme():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, state=None)
    CLS.on_bar(stub, _market_bar(99.01, 99.0, 99.005))  # activates trail
    assert stub._trail_active is True
    assert stub._stop_price == pytest.approx(99.0 * (1 + _preset()["strategy"]["trail_offset_pct"] / 100))
    assert calls == []


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], state=BUY)
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert calls == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
