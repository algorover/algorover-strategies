"""Strategy Refactor V3 contract tests: managed sizing, exposure gate, reversal and risk exit."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_inside_bar_trend import strategy as module
from strategies.double_inside_bar_trend.strategy import DoubleInsideBarTrend as S
from strategies.double_inside_bar_trend.strategy import DoubleInsideBarTrendConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
INSTRUMENT = "TEST-INSTRUMENT"
BAR = BarType.from_str(PRESET["strategy"]["bar_type"])


def _sizing_stub(**overrides):
    cfg = {**PRESET["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._quantity(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = PRESET["strategy"]
    one = _size(_sizing_stub(max_equivalent_leverage=100.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=cfg["leverage"] * 2, max_equivalent_leverage=100.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    cfg = SimpleNamespace(**PRESET["strategy"])
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}.get(kind)
    assert _size(_sizing_stub(), **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**PRESET["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    strategy = S(_config())
    c = strategy.config
    manifest_profile = MANIFEST["execution_profile"]
    for venue in PRESET["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    assert c.leverage == manifest_profile["default_leverage"] == manifest_profile["required_leverage"]
    assert manifest_profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert 0 < c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in MANIFEST["parameter_definitions"]}
    assert set(definitions) == set(PRESET["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Order-flow behaviour (risk multiplier, source exit, latch) ------------------------


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close),
                           open=_price(close if open_ is None else open_))


def _multiplier_stub(**overrides):
    return SimpleNamespace(
        config=SimpleNamespace(**{**PRESET["strategy"], **overrides}),
        instrument=SimpleNamespace(price_increment=_price(0.1)),
        _pending_stop_ticks=10000,  # 1000.0 price distance
    )


def test_risk_multiplier_maps_source_risk_and_is_bounded_by_budget():
    stub = _multiplier_stub()
    # 1% of capital lost over a 1000 stop at price 50000: 0.5 x capital notional of a 1.0 budget.
    assert S._risk_size_multiplier(stub, 50000.0) == pytest.approx(0.5 / stub.config.order_fraction)
    tight = _multiplier_stub()
    tight._pending_stop_ticks = 100
    assert S._risk_size_multiplier(tight, 50000.0) == 1.0
    assert S._risk_size_multiplier(_multiplier_stub(use_risk_management=False), 50000.0) == 1.0


def test_maximum_multiplier_stays_inside_exposure_cap(capsys):
    assert _size(_sizing_stub(), strategy_size_multiplier=1.0) is not None
    event = _event(capsys)
    assert event["context"]["target_notional"] <= event["context"]["maximum_notional"]


def _flow_stub(*, long=False, short=False, pending=False):
    calls = []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _advance=lambda bar: None, _atr=None,
        _exit_pending=False, _entry_submitted=False, _pending_side=OrderSide.BUY,
        _stop_price=90.0, _take_profit_price=120.0,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_pending_entry=lambda bar: calls.append(("enter",)),
        _pending_crossed=lambda bar: True,
    )
    for name in ("_manage_exit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def test_stop_touch_cancels_closes_reduce_only_and_latches():
    stub, calls = _flow_stub(long=True)
    S.on_bar(stub, _bar(100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_no_exit_inside_levels():
    stub, calls = _flow_stub(long=True)
    S.on_bar(stub, _bar(119.0, 91.0, 95.0))
    assert calls == []


def test_latch_blocks_entry_until_flat_without_pending():
    stub, calls = _flow_stub(pending=True)
    stub._exit_pending = True
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and ("enter",) not in calls
    stub._has_pending = lambda: False
    stub._pending_side = OrderSide.BUY
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_existing_position_blocks_new_entry():
    stub, calls = _flow_stub(short=True)
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("enter",) not in calls


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.2},
    {"atr_factor": 0.001},
    {"fixed_stop_loss_pips": 0.01},
    {"risk_percent": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_keeps_source_notional_fraction():
    cfg = PRESET["strategy"]
    assert cfg["leverage"] * cfg["order_fraction"] == pytest.approx(0.95)
