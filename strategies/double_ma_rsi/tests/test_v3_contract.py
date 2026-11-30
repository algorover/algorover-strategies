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

from strategies.double_ma_rsi import strategy as module
from strategies.double_ma_rsi.strategy import DoubleMaRsiStrategy as S
from strategies.double_ma_rsi.strategy import DoubleMaRsiStrategyConfig as Config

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


# --- Hedged two-leg topology --------------------------------------------------------


def test_second_leg_allowed_and_third_leg_rejected(capsys):
    cfg = SimpleNamespace(**PRESET["strategy"])
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(_sizing_stub(max_equivalent_leverage=cfg.leverage * cfg.max_total_exposure_fraction), gross=leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(_sizing_stub(max_equivalent_leverage=cfg.leverage * cfg.max_total_exposure_fraction), gross=2 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(_sizing_stub(max_equivalent_leverage=cfg.leverage * cfg.max_total_exposure_fraction), gross=leg, reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _leg_stub(*, long_open=False, pending=(), latched=()):
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": INSTRUMENT}),
        instrument=SimpleNamespace(make_qty=lambda raw: raw),
        long_leg=module._Leg(quantity=2.5 if long_open else 0.0,
                             entry_price=100.0 if long_open else None,
                             position_id="P-L" if long_open else None),
        short_leg=module._Leg(),
        _pending_actions={}, _pending_legs=set(pending), _stop_latched=set(latched),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(client_order_id=len(submitted), **kw)),
        submit_order=lambda order, position_id=None: submitted.append((order, position_id)),
    )
    for name in ("_leg", "_leg_busy", "_release_stop_latches", "_submit_exit", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, submitted


def test_exit_closes_actual_leg_quantity_reduce_only():
    stub, submitted = _leg_stub(long_open=True)
    S._submit_exit(stub, "long", "STOP_EXIT")
    order, position_id = submitted[0]
    assert order.reduce_only is True and order.quantity == 2.5 and order.order_side == OrderSide.SELL
    assert position_id == "P-L"


def test_entry_uses_managed_quantity_and_skips_rejected_sizing():
    stub, submitted = _leg_stub()
    stub._quantity = lambda price: None
    S._submit_entry(stub, "short", 100.0)
    assert submitted == [] and "short" not in stub._pending_legs
    stub._quantity = lambda price: 1.33
    S._submit_entry(stub, "short", 100.0)
    assert submitted[0][0].quantity == 1.33 and "short" in stub._pending_legs


def test_stop_latch_blocks_reentry_until_leg_flat_without_pending():
    stub, _ = _leg_stub(long_open=True, latched={"long"})
    assert S._leg_busy(stub, "long") is True
    stub.long_leg.reset()
    stub._pending_legs.add("long")
    S._release_stop_latches(stub)
    assert "long" in stub._stop_latched
    stub._pending_legs.clear()
    S._release_stop_latches(stub)
    assert "long" not in stub._stop_latched and S._leg_busy(stub, "long") is False


def _position(pid, *, long=True, qty=2.0, avg=100.0):
    return SimpleNamespace(id=pid, is_long=long, quantity=qty, avg_px_open=avg)


def test_restart_rebuilds_legs_from_cache_so_stop_closes_and_blocks_new_leg():
    stub, submitted = _leg_stub()
    positions = [_position("P-L", long=True, qty=2.0, avg=100.0),
                 _position("P-S", long=False, qty=1.5, avg=200.0)]
    stub.id = "S-1"
    stub.cache = SimpleNamespace(positions_open=lambda **kw: positions)
    stub._sync_legs_from_cache = MethodType(S._sync_legs_from_cache, stub)
    S._sync_legs_from_cache(stub)
    assert (stub.long_leg.quantity, stub.long_leg.entry_price, stub.long_leg.position_id) == (2.0, 100.0, "P-L")
    assert (stub.short_leg.quantity, stub.short_leg.entry_price, stub.short_leg.position_id) == (1.5, 200.0, "P-S")
    assert submitted == []
    assert S._leg_busy(stub, "long") and S._leg_busy(stub, "short")
    frac = PRESET["strategy"]["stop_loss_percent"] * 0.01
    _, _, long_stop, _ = module.source_exit_signals(
        fast_ema=1.0, slow_ema=2.0, close=100.0 * (1.0 - frac) - 0.01,
        long_entry_price=stub.long_leg.entry_price, short_entry_price=stub.short_leg.entry_price,
        stop_loss_percent=PRESET["strategy"]["stop_loss_percent"])
    assert long_stop
    S._submit_exit(stub, "long", "STOP_EXIT")
    order, position_id = submitted[0]
    assert order.reduce_only is True and order.quantity == 2.0 and position_id == "P-L"
    S._sync_legs_from_cache(stub)  # idempotent while the exit is pending
    assert len(submitted) == 1


def test_restart_leg_without_avg_price_is_latch_closed_without_entry():
    stub, submitted = _leg_stub()
    stub.id = "S-1"
    stub.cache = SimpleNamespace(positions_open=lambda **kw: [_position("P-L", avg=0.0)])
    S._sync_legs_from_cache(stub)
    order, position_id = submitted[0]
    assert order.reduce_only is True and order.order_side == OrderSide.SELL and position_id == "P-L"
    assert "long" in stub._stop_latched and S._leg_busy(stub, "long")


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_order_fraction_maps_source_fixed_leg_size_at_window_median():
    cfg = PRESET["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1.0 * 75.065)
    assert cfg["order_fraction"] * 2 <= cfg["max_total_exposure_fraction"]
