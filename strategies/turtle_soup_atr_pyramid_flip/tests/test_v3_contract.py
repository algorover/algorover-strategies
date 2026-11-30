"""Strategy Refactor V3 managed-runtime contract tests for turtle_soup_atr_pyramid_flip."""

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.turtle_soup_atr_pyramid_flip import strategy as strategy_module
from strategies.turtle_soup_atr_pyramid_flip.strategy import TurtleSoupAtrPyramidFlip as Strategy
from strategies.turtle_soup_atr_pyramid_flip.strategy import TurtleSoupAtrPyramidFlipConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "turtle-soup-atr-pyramid-flip"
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
    for name in ('stop_atr_multiplier',):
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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.9, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'order_fraction': 0.2}, {'stop_atr_multiplier': 0.05}])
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
LEVELS = {"atr": 1.0, "highest_enter": 200.0, "lowest_enter": 1.0,
          "highest_exit": 200.0, "lowest_exit": 1.0}
Leg = strategy_module._Leg


def test_last_leg_fits_and_next_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    legs = stub.config.max_pyramid_legs
    leg = stub.config.initial_capital * stub.config.order_fraction
    assert _size(stub, gross=(legs - 1) * leg) is not None
    _event(capsys)
    cap = stub.config.initial_capital * stub.config.max_total_exposure_fraction
    assert _size(stub, gross=cap - 0.5 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, long=False, short=False, pending=False, avg=100.0, qty=4.0, positions=None,
          long_legs=0, short_legs=0, levels=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg,
                                            quantity=SimpleNamespace(as_double=lambda: qty))]
                           if (long or short) else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(make_qty=lambda raw: SimpleNamespace(as_double=lambda: raw)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_multiplier=2.5,
                               take_profit_atr_multiplier=2.5, pyramid_atr_multiplier=0.5,
                               max_pyramid_legs=4),
        _exit_pending=False,
        _long_legs=[Leg(101.0, 90.0, 120.0, 1.0) for _ in range(long_legs)],
        _short_legs=[Leg(99.0, 110.0, 80.0, 1.0) for _ in range(short_legs)],
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not (state["long"] or state["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order.get("reduce_only", False),
                                                 order["quantity"] if isinstance(order["quantity"], float)
                                                 else order["quantity"].as_double())),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _has_pending=lambda: state["pending"],
        _qty=lambda price: 1.0,
        _advance=lambda bar, trade: dict(levels or LEVELS),
    )
    for name in ("_latch_exit", "_untracked_position", "_position_quantity", "_add_leg",
                 "_open_side", "_process_leg_exits", "_close_legs", "_reduce_leg"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, close=100.0, high=None, low=None):
    Strategy.on_bar(stub, _bar(BAR, high=high or close + 1, low=low or close - 1, close=close))


def test_last_allowed_leg_is_added_and_next_is_not():
    stub, calls, _ = _stub(long=True, long_legs=3)
    _run(stub, close=100.0)
    assert calls == [("submit", OrderSide.BUY, False, 1.0)] and len(stub._long_legs) == 4
    _run(stub, close=99.0)
    assert len(calls) == 1


def test_leg_stop_reduces_recorded_quantity_reduce_only():
    stub, calls, _ = _stub(long=True, long_legs=2, qty=2.0)
    stub._long_legs[0].stop_price = 99.5
    stub._long_legs[1].entry_price = 100.0
    _run(stub, close=100.0, low=99.0)
    assert calls[0] == ("submit", OrderSide.SELL, True, 1.0)
    assert len(stub._long_legs) == 1


def test_channel_clear_closes_actual_position_reduce_only():
    levels = dict(LEVELS, highest_exit=99.0)
    stub, calls, _ = _stub(long=True, long_legs=2, levels=levels)
    stub._long_legs[1].entry_price = 100.0
    _run(stub, close=100.0)
    assert calls[:2] == [("cancel",), ("close", True)] and stub._long_legs == []


def test_no_entry_while_not_flat():
    levels = dict(LEVELS, lowest_enter=100.5)
    stub, calls, _ = _stub(short=True, short_legs=1, levels=levels)
    stub._short_legs[0].entry_price = 100.0
    _run(stub, close=100.0)
    assert not [c for c in calls if c[0] == "submit" and c[1] == OrderSide.BUY]


def test_restarted_position_without_legs_is_latch_closed():
    stub, calls, _ = _stub(long=True, long_legs=0)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_position_without_average_price_is_latch_closed():
    stub, calls, _ = _stub(long=True, long_legs=1, positions=[])
    _run(stub)
    assert calls == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _run(stub)
    assert stub._exit_pending is True and calls == [("cancel",)]
    state["pending"] = False
    _run(stub)
    assert stub._exit_pending is False
