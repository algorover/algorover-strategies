"""Strategy Refactor V3 managed-runtime contract tests for turtle_dual_system_pyramid."""

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.turtle_dual_system_pyramid import strategy as strategy_module
from strategies.turtle_dual_system_pyramid.strategy import TurtleDualSystemPyramid as Strategy
from strategies.turtle_dual_system_pyramid.strategy import TurtleDualSystemPyramidConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "turtle-dual-system-pyramid"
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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.9, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'pyramid_leg_fraction': 0.31}, {'order_fraction': 0.45}, {'stop_atr_multiplier': 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(bar_type, *, open_=None, high, low, close, ts=0):
    return SimpleNamespace(bar_type=bar_type, open=_price(close if open_ is None else open_),
                           high=_price(high), low=_price(low), close=_price(close),
                           ts_event=ts, ts_init=ts)


def test_pyramid_leg_uses_bounded_multiplier(capsys):
    cfg = _preset()["strategy"]
    stub = _sizing_stub()
    ratio = cfg["pyramid_leg_fraction"] / cfg["order_fraction"]
    quantity = _size(stub, size_multiplier=ratio)
    expected = cfg["initial_capital"] * cfg["leverage"] * cfg["pyramid_leg_fraction"] / 200.0
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    assert _event(capsys)["context"]["strategy_size_multiplier"] == pytest.approx(ratio)


def test_all_source_units_fit_the_envelope(capsys):
    cfg = _preset()["strategy"]
    stub = _sizing_stub()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    first = cfg["initial_capital"] * cfg["order_fraction"]
    leg = cfg["initial_capital"] * cfg["pyramid_leg_fraction"]
    ratio = cfg["pyramid_leg_fraction"] / cfg["order_fraction"]
    assert _size(stub, gross=first + (5 - 2) * leg, size_multiplier=ratio) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    cap = cfg["initial_capital"] * cfg["max_total_exposure_fraction"]
    assert _size(stub, gross=cap - 0.5 * leg, size_multiplier=ratio) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
LEVELS = {"atr": 1.0, "s1_long": 200.0, "s2_long": 200.0, "s1_short": 1.0, "s2_short": 1.0,
          "exit_long_s1": 1.0, "exit_long_s2": 1.0, "exit_short_s1": 200.0, "exit_short_s2": 200.0}


def _stub(*, long=False, short=False, pending=False, avg=100.0, positions=None, system=1,
          legs=1, levels=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
             if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_multiplier=1.5,
                               pyramid_profit_atr=0.5, max_pyramid_legs=5,
                               pyramid_leg_fraction=0.06, order_fraction=0.3),
        _exit_pending=False, _deferred_long=None, _active_system=system, _pyramid_legs=legs,
        _skip=False, _unskip_buffer_long=False, _unskip_buffer_short=False,
        _buy_price_long=99.0, _buy_price_short=101.0, _stop_loss_long=50.0, _stop_loss_short=150.0,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not (state["long"] or state["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _has_pending=lambda: state["pending"],
        _submit=lambda side, mult, price: (calls.append(("submit", side, mult)) or True),
        _advance=lambda bar, trade: dict(levels or LEVELS),
    )
    for name in ("_latch_exit", "_avg_entry", "_reset_position_state", "_maybe_pyramid_long",
                 "_maybe_pyramid_short", "_leg_multiplier", "_enter_long", "_enter_short",
                 "_long_exit_stop", "_short_exit_stop"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, close=100.0, high=None, low=None):
    Strategy.on_bar(stub, _bar(BAR, high=high or close + 1, low=low or close - 1, close=close))


def test_last_allowed_leg_is_added_and_next_is_not():
    stub, calls, _ = _stub(long=True, legs=4)
    _run(stub, close=100.0)
    assert calls == [("submit", OrderSide.BUY, pytest.approx(0.2))] and stub._pyramid_legs == 5
    stub._buy_price_long = 99.0
    _run(stub, close=100.0)
    assert len(calls) == 1


def test_long_breakout_while_short_closes_first_then_opens():
    levels = dict(LEVELS, s1_long=100.5)
    stub, calls, state = _stub(short=True, levels=levels)
    stub._buy_price_short = 100.0
    _run(stub, close=100.0, high=101.0)
    assert calls == [("close", True)]
    assert stub._deferred_long == (1, 100.5, 1.0)
    state["short"] = False
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert len(calls) == 1
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("submit", OrderSide.BUY, 1.0) and stub._active_system == 1


def test_only_one_entry_per_bar_from_flat():
    levels = dict(LEVELS, s1_long=100.5, s1_short=99.5)
    stub, calls, _ = _stub(system=0, legs=0, levels=levels)
    _run(stub, close=100.0, high=101.0, low=99.0)
    assert calls == [("submit", OrderSide.BUY, 1.0)]


def test_stop_exit_uses_latch():
    stub, calls, _ = _stub(long=True)
    stub._stop_loss_long = 99.5
    _run(stub, close=100.0, low=99.0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert stub._active_system == 0


def test_restarted_position_is_latch_closed():
    stub, calls, _ = _stub(long=True, system=0)
    _run(stub)
    assert calls == [("cancel",), ("close", True)]


def test_position_without_average_price_is_latch_closed():
    stub, calls, _ = _stub(long=True, positions=[])
    _run(stub)
    assert calls == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, system=0, legs=0)
    stub._exit_pending = True
    _run(stub)
    assert stub._exit_pending is True and calls == [("cancel",)]
    state["pending"] = False
    _run(stub)
    assert stub._exit_pending is False
