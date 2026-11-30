from __future__ import annotations

import json
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy

from strategies.meerkat.strategy import Meerkat
from strategies.meerkat.strategy import MeerkatConfig
from strategies.meerkat.strategy import _trailing_lock_pct


def test_local_discovery() -> None:
    descriptor = resolve_strategy("meerkat", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Meerkat
    assert descriptor.config_cls is MeerkatConfig


def test_trailing_ladder_unchanged() -> None:
    assert _trailing_lock_pct(5.0) is None
    assert _trailing_lock_pct(10.0) == 0.0
    assert _trailing_lock_pct(20.0) == 45.0
    assert _trailing_lock_pct(90.0) == 88.0


def test_research_preset_matches_default_strategy_block() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    default = json.loads((root / "default.json").read_text(encoding="utf-8"))["strategy"]
    research = json.loads((root / "research.json").read_text(encoding="utf-8"))["strategy"]
    assert set(research) == set(default)
    assert research["leverage"] == 1.0 and research["order_fraction"] == 0.95


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.meerkat import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.Meerkat
CONFIG_CLS = strategy_module.MeerkatConfig
SIZE_METHOD = "_position_quantity"
SLUG = "meerkat"
LEGACY_NOTIONAL = 1.0
INVALID = [{"max_total_exposure_fraction": 0.5}, {"stop_loss_roe_pct": 0.05},
           {"roe_reference_leverage": 0.5}, {"max_total_exposure_fraction": 1.5},
           {"leverage": 0.5}, {"order_fraction": 1.5}]
STOP_PARAMS = ["stop_loss_roe_pct", "roe_reference_leverage"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Loss-exit / latch / restart behaviour (stubbed engine) --------------------------

BOUND = ["_manage_open_position", "_rebuild_entry_state", "_position_roe_pct",
         "_average_entry_price", "_close_position", "_clear_entry_state", "_latch_exit",
         "_has_pending"]


def _close_bar(close, ts=0):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", roe_reference_leverage=5.0,
                               stop_loss_roe_pct=18.0, max_hold_hours=36),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not (state["long"] or state["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: [1] if state["pending"] else [],
                              orders_inflight=lambda **kw: []),
        log=SimpleNamespace(info=lambda msg: None),
        _entry_price=None, _entry_side=None, _entry_leverage=1.0, _entry_ns=None,
        _peak_roe_pct=0.0, _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _enter_state(stub, side, price):
    stub._entry_price, stub._entry_side, stub._entry_leverage, stub._entry_ns = price, side, 5.0, 0


def test_roe_stop_keeps_price_move_semantics_and_latches():
    stub, calls, _ = _stub(long=True)
    _enter_state(stub, OrderSide.BUY, 100.0)
    assert Strategy._manage_open_position(stub, _close_bar(96.41), None) is True
    assert not calls
    Strategy._manage_open_position(stub, _close_bar(96.39), None)
    assert calls[:2] == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._entry_side is None
    stub, calls, _ = _stub(short=True)
    _enter_state(stub, OrderSide.SELL, 100.0)
    Strategy._manage_open_position(stub, _close_bar(103.61), None)
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_rebuilds_entry_from_average_fill():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    Strategy._manage_open_position(stub, _close_bar(199.0, ts=5), None)
    assert not calls and stub._entry_price == 200.0 and stub._entry_side == OrderSide.BUY
    assert stub._entry_leverage == 5.0 and stub._entry_ns == 5
    Strategy._manage_open_position(stub, _close_bar(192.79, ts=6), None)
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_without_recorded_position_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert Strategy._manage_open_position(stub, _close_bar(100.0), None) is True
    assert calls[:2] == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_with_nothing_pending():
    stub, calls, state = _stub(long=True)
    assert Strategy._latch_exit(stub, True) is True and ("close", True) in calls
    state["long"], state["pending"] = False, True
    assert Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert Strategy._latch_exit(stub, False) is False and stub._exit_pending is False


def test_signal_bar_does_not_enter_while_exit_latched():
    stub, calls, state = _stub(long=True)
    stub._exit_pending = True
    stub.instrument = object()
    for name in ("_is_hourly_bar", "_is_trend_bar", "_is_daily_bar"):
        setattr(stub, name, lambda bar: False)
    stub._is_signal_bar = lambda bar: True
    stub._enter = lambda *a: calls.append(("enter",))
    Strategy.on_bar(stub, SimpleNamespace(ts_event=0))
    assert ("close", True) in calls and ("enter",) not in calls
