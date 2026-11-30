"""Signal and Strategy Refactor V3 contract tests for Iguana."""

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
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.iguana import strategy as module
from strategies.iguana.strategy import Iguana as S
from strategies.iguana.strategy import IguanaConfig
from strategies.iguana.strategy import _trend_direction
from strategies.iguana.strategy import _trend_strength
from strategies.iguana.strategy import _volume_trend


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides) -> IguanaConfig:
    cfg = {**PRESET["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IguanaConfig(**cfg)


# --- signal helpers (unchanged source semantics) ---------------------------------------


def test_trend_strength_and_direction():
    closes = [100.0] + [101.0] * 23 + [103.0]
    strength = _trend_strength(closes, 24)
    assert strength == pytest.approx(3.0)
    assert _trend_direction(strength, 1.5) == "LONG"
    assert _trend_direction(-2.0, 1.5) == "SHORT"
    assert _trend_direction(1.0, 1.5) is None
    assert _trend_strength([100.0] * 24, 24) is None


def test_volume_trend_half_over_half():
    assert _volume_trend([10.0, 10.0, 10.0, 12.0, 12.0, 12.0], 6) == pytest.approx(20.0)
    assert _volume_trend([1.0, 2.0], 6) == 0.0


def test_preset_resolves_composite_signal_bars():
    strategy = S(_config())
    assert str(strategy.signal_bar_type).endswith("4-HOUR-LAST-INTERNAL")
    assert strategy.composite_bar_type is not None


# --- managed sizing ----------------------------------------------------------------------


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
        result = S._position_quantity(stub, price)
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
    double = _size(_sizing_stub(leverage=cfg["leverage"] * 2,
                                max_equivalent_leverage=cfg["max_equivalent_leverage"] * 2))
    _event(capsys)
    assert double == pytest.approx(full * 2, abs=0.02)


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
    assert calls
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


# --- order flow: risk exit, latch, restart, no reversal while open ----------------------


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, high=100.2, low=99.8, close=100.0, volume=10.0):
    return SimpleNamespace(high=_price(high), low=_price(low), close=_price(close), volume=_price(volume))


def _flow_stub(*, side=1, avg=100.0, pending=False, history=0):
    calls = []
    cfg = {**PRESET["strategy"], "instrument_id": "TEST"}
    stub = SimpleNamespace(
        id="strategy",
        instrument=object(),
        config=SimpleNamespace(**cfg),
        _exit_pending=False,
        _closes=[100.0] * history,
        _volumes=[10.0] * history,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
        _is_signal_bar=lambda bar: True,
    )
    stub.state = {"side": side, "avg": avg, "pending": pending}
    stub._current_side = lambda: stub.state["side"]
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] else None
    stub._has_pending_orders = lambda: stub.state["pending"]
    stub._append_bar = lambda bar: (stub._closes.append(bar.close.as_double()),
                                    stub._volumes.append(bar.volume.as_double()))
    for name in ("_latch_risk_exit", "_stop_breached", "_entry_score"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


@pytest.mark.parametrize("side,bar", [(1, _bar(low=90.0)), (-1, _bar(high=110.0))])
def test_stop_breach_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True)
    S.on_bar(stub, bar)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    # Next bar no longer breaches, history is not ready and an order is pending: still closing.
    S.on_bar(stub, _bar())
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_stop_boundary_uses_scaled_comparison():
    stub, _ = _flow_stub(side=1)
    assert S._stop_breached(stub, _bar(low=90.01), 1) is False
    assert S._stop_breached(stub, _bar(low=90.0), 1) is True
    assert S._stop_breached(stub, _bar(high=109.99), -1) is False
    assert S._stop_breached(stub, _bar(high=110.0), -1) is True
    assert S._stop_breached(stub, _bar(low=1.0), 0) is False


def test_restart_rebuilds_stop_from_average_fill_or_closes():
    # A restarted strategy has no in-memory entry state: the stop comes from avg_px_open.
    stub, calls = _flow_stub(side=1, avg=200.0)
    S.on_bar(stub, _bar(high=181.0, low=179.0, close=180.0))
    assert calls == ["cancel", ("close", True)]
    # Open position whose average fill is unreadable fails closed.
    stub, calls = _flow_stub(side=-1, avg=None)
    stub._average_entry = lambda: None
    S.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_open_position_is_closed_not_reversed_on_opposite_trend():
    stub, calls = _flow_stub(side=1, history=30)
    stub._closes[-24] = 110.0  # 4-day change about -9%: SHORT with a strong score
    S.on_bar(stub, _bar(close=100.0, low=99.9, high=100.1))
    assert calls == [("close", True)]
    stub._enter.assert_not_called()


def test_flat_entry_waits_for_pending_order_then_enters():
    stub, calls = _flow_stub(side=0, pending=True, history=30)
    stub._closes[-24] = 90.0
    stub._volumes[-3:] = [30.0, 30.0, 30.0]
    S.on_bar(stub, _bar(close=100.0, volume=30.0))
    stub._enter.assert_not_called()
    stub.state["pending"] = False
    stub._closes[-24] = 90.0
    S.on_bar(stub, _bar(close=100.0, volume=30.0))
    stub._enter.assert_called_once_with(OrderSide.BUY, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        composite_bar_type="composite",
        signal_bar_type="signal",
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), ("unsubscribe", "composite")]


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.8, "max_total_exposure_fraction": 0.72},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert "notional_fraction" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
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


def test_research_preset_uses_managed_contract():
    research = json.loads((PACKAGE / "configs" / "research.json").read_text(encoding="utf-8"))["strategy"]
    assert "notional_fraction" not in research
    cfg = {**research}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    strategy = S(IguanaConfig(**cfg))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
