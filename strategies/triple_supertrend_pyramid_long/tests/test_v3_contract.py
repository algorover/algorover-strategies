"""Strategy Refactor V3 managed-runtime contract tests for triple_supertrend_pyramid_long."""

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_supertrend_pyramid_long import strategy as strategy_module
from strategies.triple_supertrend_pyramid_long.strategy import TripleSupertrendPyramidLong as Strategy
from strategies.triple_supertrend_pyramid_long.strategy import TripleSupertrendPyramidLongConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "triple-supertrend-pyramid-long"
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")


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
    for name in ():
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["benchmark_directionality"] == "long_only"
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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.9, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'order_fraction': 0.34}])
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


def test_last_layer_fits_and_next_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.order_fraction
    assert _size(stub, gross=2 * leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=3 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, long=False, pending=False, avg=100.0, positions=None, layers=0):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg)] if long else [])
             if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, use_entry_sl=True,
                               use_all_downtrend_exit=True, use_avg_price_in_loss=True),
        _exit_pending=False, _entry_prices=[90.0] * layers, _entry_sl_armed=[False] * 3,
        _long2_fired=False, _long3_fired=False, _highest_green=0.0,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_flat=lambda i: not state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _has_pending=lambda: state["pending"],
        _add_layer=lambda price: calls.append(("add", price)),
    )
    for name in ("_latch_exit", "_maybe_exit", "_maybe_enter", "_average_entry"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _state(close=100.0, open_=100.0, dir1=1, dir2=1, dir3=-1, high=101.0):
    return {"high": high, "low": 99.0, "close": close, "open": open_, "st1": 100.0,
            "dir1": dir1, "dir2": dir2, "dir3": dir3}


def test_fourth_layer_is_not_submitted():
    stub, calls, _ = _stub(long=True, layers=3)
    Strategy._maybe_enter(stub, None, _state(dir1=-1, dir2=1, dir3=-1))
    assert calls == []
    stub2, calls2, _ = _stub(layers=0)
    Strategy._maybe_enter(stub2, None, _state(dir1=-1, dir2=1, dir3=-1))
    assert calls2 == [("add", 100.0)]


def test_restarted_long_gets_no_adds():
    stub, calls, _ = _stub(long=True, layers=0)
    Strategy._maybe_enter(stub, None, _state(dir1=-1, dir2=1, dir3=-1))
    assert calls == []


def test_close_below_average_exits_through_latch():
    stub, calls, _ = _stub(long=True, avg=100.0, layers=1)
    Strategy._maybe_exit(stub, None, _state(close=99.99))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert stub._entry_prices == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    stub._advance = lambda bar, trade: None
    Strategy.on_bar(stub, _bar(BAR, high=1.0, low=1.0, close=1.0))
    assert stub._exit_pending is True
    state["pending"] = False
    Strategy.on_bar(stub, _bar(BAR, high=1.0, low=1.0, close=1.0))
    assert stub._exit_pending is False


def test_long_without_average_price_is_latch_closed():
    stub, calls, _ = _stub(long=True, positions=[])
    stub._advance = lambda bar, trade: None
    Strategy.on_bar(stub, _bar(BAR, high=1.0, low=1.0, close=1.0))
    assert calls == [("cancel",), ("close", True)]
