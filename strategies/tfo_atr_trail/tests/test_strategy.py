from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tfo_atr_trail.strategy import TfoAtrTrail
from strategies.tfo_atr_trail.strategy import TfoAtrTrailConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        cfg = TfoAtrTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strat = TfoAtrTrail(cfg)
        self.assertIsNotNone(strat)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.tfo_atr_trail import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.TfoAtrTrail
CfgCls = strategy_module.TfoAtrTrailConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    capital = _preset()["strategy"]["initial_capital"]
    assert float(one) == pytest.approx(capital * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(capital * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) > float(one)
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_maps_legacy_notional_fraction():
    cfg = _config()
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(30000.0)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def test_long_stop_loss_boundary():
    hit = strategy_module.long_stop_loss_hit
    assert hit(90.0, 100.0, 10.0)
    assert not hit(90.01, 100.0, 10.0)
    assert not hit(1.0, 0.0, 10.0)


def _bar_stub(*, long=True, pending=False, average=100.0):
    calls = []
    state = {"long": long, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _entry_price=0.0, _trail_armed=False, _trail_peak=0.0,
        _tfo=SimpleNamespace(value=0.0, initialized=True), _volatility=None,
        _tr_ema=SimpleNamespace(initialized=True), _update=lambda bar: None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        _average_entry=lambda: average if state["long"] else None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    stub._latch_exit = MethodType(Cls._latch_exit, stub)
    return stub, calls, state


def _stub_bar(low):
    return SimpleNamespace(bar_type="BT", low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: 100.0))


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub()
    Cls.on_bar(stub, _stub_bar(90.01))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, pending=True)
    Cls.on_bar(stub, _stub_bar(100.0))
    assert stub._exit_pending is True and calls[-1] == ("cancel", INSTRUMENT)
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar(100.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_is_protected_by_stop_from_average_fill():
    # After a restart no entry/trail state exists; the stop is rebuilt from avg_px_open.
    stub, calls, _ = _bar_stub(average=200.0)
    Cls.on_bar(stub, _stub_bar(180.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
