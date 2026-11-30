"""Strategy Refactor V3 contract tests (managed sizing, exposure gate, exits)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_volume_breakout_trail_long import strategy as strategy_module
from strategies.ema_rsi_volume_breakout_trail_long.strategy import (
    EmaRsiVolumeBreakoutTrailLong as Cls,
    EmaRsiVolumeBreakoutTrailLongConfig as ConfigCls,
)

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-rsi-volume-breakout-trail-long"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
HELPERS = ("_latch_exit", "_manage_exit", "_clear_stops")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return ConfigCls(**cfg)


# --- managed sizing -----------------------------------------------------------------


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    submits = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr == "submit_order"]
    assert len(submits) == 1


# --- behaviour on bars ------------------------------------------------------------------


def _stub(*, long=False, short=False, pending=False, entry=False, armed=True, enter_ok=True):
    calls = []
    real = Cls(_config())
    state = {"pending": pending}
    stub = SimpleNamespace(**vars(real))

    def enter(side, price):
        calls.append(("enter", side))
        return enter_ok

    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=_config(),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=enter,
        _atr=SimpleNamespace(value=1.0),
        _ema_fast=SimpleNamespace(initialized=True, value=99.0),
        _entry_ref_low=95.0,
    )
    for name in HELPERS:
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    stub._advance = lambda *args, **kwargs: entry
    if armed and long:
        stub._stop_price = 90.0
    return stub, calls, state


def _bar(high=100.01, low=99.99, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda v=v: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


def test_entry_arms_stop_from_prior_low_minus_atr():
    stub, calls, _ = _stub(entry=True)
    Cls.on_bar(stub, _bar(high=101.0, close=100.0))
    assert calls == [("enter", OrderSide.BUY)]
    assert stub._stop_price == pytest.approx(94.5)
    assert stub._trail_high == 101.0 and stub._trail_active is True


def test_rejected_entry_leaves_no_stale_stop():
    stub, calls, _ = _stub(entry=True, enter_ok=False)
    Cls.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.BUY)] and stub._stop_price == 0.0


def test_stop_breach_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, entry=True)
    Cls.on_bar(stub, _bar(high=95.0, low=90.0, close=91.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True


def test_stop_boundary_is_inclusive():
    stub, calls, _ = _stub(long=True)
    stub._ema_fast = SimpleNamespace(initialized=True, value=200.0)  # keep trail inactive
    Cls.on_bar(stub, _bar(high=95.0, low=90.01, close=91.0))
    assert calls == []
    Cls.on_bar(stub, _bar(high=95.0, low=90.0, close=91.0))
    assert calls == [("cancel",), ("close", True)]


def test_trail_exit_uses_latch():
    stub, calls, _ = _stub(long=True)
    Cls.on_bar(stub, _bar(high=110.0, low=109.0, close=109.5))
    assert calls == [] and stub._trail_stop == pytest.approx(108.0)
    Cls.on_bar(stub, _bar(high=109.0, low=108.0, close=108.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_stop_or_unexpected_short_is_closed():
    stub, calls, _ = _stub(long=True, armed=False)
    Cls.on_bar(stub, _bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub2, calls2, _ = _stub(short=True)
    Cls.on_bar(stub2, _bar())
    assert calls2 == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_without_pending_and_blocks_entries():
    stub, calls, state = _stub(pending=True, entry=True)
    stub._exit_pending = True
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


def test_no_entry_while_long_open_or_order_pending():
    stub, calls, _ = _stub(long=True, entry=True)
    Cls.on_bar(stub, _bar())
    stub2, calls2, _ = _stub(entry=True, pending=True)
    Cls.on_bar(stub2, _bar())
    assert not [c for c in calls + calls2 if c[0] == "enter"]


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.2},
                                       {"ema_fast_length": 20}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    venues = [preset["backtest"]["venues"]["BINANCE"]] + [
        v for variant in preset["backtest"].get("venue_variants", {}).values()
        for v in variant.get("venues", {}).values()
    ]
    for venue in venues:
        assert cfg.initial_capital == venue["starting_balance"]
        assert cfg.leverage == venue["default_leverage"]
    assert cfg.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.leverage * cfg.order_fraction == pytest.approx(0.3)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.max_equivalent_leverage >= cfg.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert manifest["taxonomy"]["directionality"] == "long_only"
