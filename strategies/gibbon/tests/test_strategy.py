from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.gibbon.scoring import sizing_for
from strategies.gibbon.strategy import APEX_TIER_FRACTION, Gibbon, GibbonConfig  # noqa: F401


def test_discovery_resolves_package():
    descriptor = resolve_strategy("gibbon", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Gibbon
    assert descriptor.config_cls is GibbonConfig


def test_apex_tier_is_the_largest_scoring_tier():
    fractions = [lev * margin / 100.0 for lev, margin in
                 (sizing_for(band, scale, {}) for band in ("apex", "good", "base")
                  for scale in (1.0, 0.6))]
    assert max(fractions) == APEX_TIER_FRACTION


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.gibbon import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.Gibbon
V3_CONFIG = strategy_module.GibbonConfig
SIZING = V3_CLASS._position_quantity
SLUG = "gibbon"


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.7}, {"stop_loss_roe_pct": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
from nautilus_trader.model.enums import OrderSide


def test_v3_tier_multiplier_scales_below_the_apex_fraction(capsys):
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        apex = SIZING(stub, 100.0)
        base = SIZING(stub, 100.0, 0.042 * 3.0 / APEX_TIER_FRACTION)
    assert float(apex) == pytest.approx(100000.0 * 0.7 / 200.0, abs=0.01)
    assert float(base) == pytest.approx(100000.0 * 0.042 * 3.0 / 200.0, abs=0.01)


def _gibbon_stub(*, flat=True, pending=False, entry_price=None):
    calls = []
    live = {"flat": flat, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id="ETHUSDT-PERP.BINANCE", stop_loss_roe_pct=15.0,
                                         weak_peak_cut_hours=36, weak_peak_min_roe_pct=2.5,
                                         retrace_threshold_roe_pct=8.0),
        portfolio=SimpleNamespace(is_flat=lambda i: live["flat"]),
        cache=SimpleNamespace(orders_open=lambda **kw: live["pending"],
                              orders_inflight=lambda **kw: False),
        log=SimpleNamespace(info=lambda msg: None),
        _exit_pending=False, _entry_price=entry_price,
        _entry_side=OrderSide.BUY if entry_price else None,
        _entry_leverage=5.0, _entry_ns=0, _peak_roe_pct=0.0,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_close_position", "_clear_entry_state",
                 "_manage_open_position", "_position_roe_pct", "_average_entry_price"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def _gibbon_bar(close, ts=0):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def test_v3_unrecorded_position_after_restart_is_closed_through_latch():
    stub, calls, _ = _gibbon_stub(flat=False, entry_price=None)
    assert V3_CLASS._manage_open_position(stub, _gibbon_bar(100.0), None) is True
    assert calls == [("cancel", "ETHUSDT-PERP.BINANCE"), ("close", "ETHUSDT-PERP.BINANCE", True)]
    assert stub._exit_pending is True


def test_v3_roe_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, live = _gibbon_stub(flat=False, entry_price=100.0)
    # Tier leverage 5: -15% ROE is a 3% adverse move.
    assert V3_CLASS._manage_open_position(stub, _gibbon_bar(97.01), None) is True
    assert calls == []
    assert V3_CLASS._manage_open_position(stub, _gibbon_bar(97.0), None) is True
    assert calls == [("cancel", "ETHUSDT-PERP.BINANCE"), ("close", "ETHUSDT-PERP.BINANCE", True)]
    live["flat"], live["pending"] = True, True
    assert V3_CLASS._latch_exit(stub) is True and stub._exit_pending is True
    live["pending"] = False
    assert V3_CLASS._latch_exit(stub) is False and stub._exit_pending is False
