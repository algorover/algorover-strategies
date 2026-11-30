"""Strategy Refactor V3 contract tests: managed sizing, exposure gate and risk exit."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_swing_sniper import strategy as module
from strategies.ema_rsi_swing_sniper.strategy import EmaRsiSwingSniper as S
from strategies.ema_rsi_swing_sniper.strategy import EmaRsiSwingSniperConfig
from strategies.ema_rsi_swing_sniper.strategy import average_entry_stop_breached


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = dict(PRESET["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else stub.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._quantity(stub, price)
    reader.assert_called_once_with(
        stub.portfolio, stub.cache, [stub.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys):
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_approval_is_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = PRESET["strategy"]
    full = _size(_sizing_stub())
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    half = _size(_sizing_stub(leverage=cfg["leverage"] / 2))
    _event(capsys)
    assert half == pytest.approx(full / 2, abs=0.01)


def test_preset_sizes_legacy_one_unit_at_median_price(capsys):
    stub = _sizing_stub()
    stub.instrument.multiplier = 1.0
    assert _size(stub, price=61.133) == pytest.approx(1.0, abs=0.011)
    _event(capsys)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_opening_rejected_when_exposure_cap_exceeded(kind, capsys):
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
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert len(calls) == 1
    required = {
        "current_equity", "current_gross_exposure",
        "reserved_open_order_exposure", "max_equivalent_leverage",
    }
    for call in calls:
        assert required <= {keyword.arg for keyword in call.keywords}
    readers = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in {"balance_total", "balance_free", "account_for_venue"}
    ]
    assert not readers, "strategy must not read account balance to size orders"


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, high=100.2, low=99.8, close=100.0):
    return SimpleNamespace(open=_price(close), high=_price(high), low=_price(low), close=_price(close))


def _flow_stub(*, long=True, avg=100.0, pending=False, event=None, reference=None):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        signal=SimpleNamespace(update=lambda **kwargs: stub.state["event"]),
        exit_reference_close=reference,
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=Mock(),
    )
    stub.state = {"long": long, "avg": avg, "pending": pending, "event": event}
    stub.portfolio = SimpleNamespace(is_net_long=lambda ident: stub.state["long"])
    stub.cache = SimpleNamespace(
        positions_open=lambda **kwargs: (
            [SimpleNamespace(avg_px_open=stub.state["avg"])] if stub.state["long"] else []
        ),
    )
    stub._has_pending_orders = lambda: stub.state["pending"]
    for name in ("_latch_risk_exit", "_average_stop_breached"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def test_fill_stop_boundary_is_exact():
    assert average_entry_stop_breached(average_entry=100.0, low=94.9, stop_loss_pct=5.1)
    assert not average_entry_stop_breached(average_entry=100.0, low=94.91, stop_loss_pct=5.1)


def test_fill_stop_latches_reduce_only_close_until_flat():
    stub, calls = _flow_stub(long=True, pending=True, event="ENTER_LONG")
    S._process_bar(stub, _bar(low=94.9, close=95.0), allow_orders=True)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    # Next bar no longer breaches and an order is pending: the latch keeps closing.
    S._process_bar(stub, _bar(), allow_orders=True)
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["long"] = False
    S._process_bar(stub, _bar(), allow_orders=True)
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S._process_bar(stub, _bar(), allow_orders=True)
    assert not stub._exit_pending
    stub._enter_long.assert_not_called()


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # After a restart the moving reference close is unknown (None); the fill-anchored
    # stop still protects the recovered position.
    stub, calls = _flow_stub(long=True, avg=200.0, reference=None)
    S._process_bar(stub, _bar(high=191.0, low=189.8, close=190.0), allow_orders=True)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_open_long_inside_band_keeps_source_exits():
    stub, calls = _flow_stub(long=True, reference=100.0, event="EXIT_LONG")
    S._process_bar(stub, _bar(), allow_orders=True)
    assert calls == [("close", True)]
    assert not stub._exit_pending
    assert stub.exit_reference_close == 100.0
    stub._enter_long.assert_not_called()


def test_entry_only_when_flat_without_pending_orders():
    stub, calls = _flow_stub(long=False, pending=True, event="ENTER_LONG")
    S._process_bar(stub, _bar(), allow_orders=True)
    stub._enter_long.assert_not_called()
    stub.state["pending"] = False
    S._process_bar(stub, _bar(), allow_orders=True)
    stub._enter_long.assert_called_once_with(100.0)
    stub.state["long"] = True
    S._process_bar(stub, _bar(), allow_orders=True)
    stub._enter_long.assert_called_once()


def test_rejected_sizing_submits_nothing():
    stub = SimpleNamespace(_quantity=lambda price: None, submit_order=Mock(), order_factory=Mock())
    S._enter_long(stub, 100.0)
    stub.submit_order.assert_not_called()


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        signal_bar_type="bar",
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return EmaRsiSwingSniperConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.001, "max_total_exposure_fraction": 0.0005},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.001},
        {"stop_loss_pct": 100.0},
        {"stop_loss": 0.00001},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    assert "quantity" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss"]["constraints"]["minimum"] > 0
    leverage = PRESET["strategy"]["leverage"]
    profile = MANIFEST["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account["default_leverage"]) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
