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

from strategies.vwma_fib_bb_rsi_tp_flip import strategy as module
from strategies.vwma_fib_bb_rsi_tp_flip.strategy import VwmaFibBbRsiTpFlipConfig
from strategies.vwma_fib_bb_rsi_tp_flip.strategy import VwmaFibBbRsiTpFlip as S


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
        result = S._qty(stub, price)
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
    double = _size(_sizing_stub(
        leverage=cfg["leverage"] * 2, max_equivalent_leverage=cfg["max_equivalent_leverage"] * 2,
    ))
    assert _event(capsys)["event"] == "order_sizing.approved"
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


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return VwmaFibBbRsiTpFlipConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": PRESET["strategy"]["max_total_exposure_fraction"] * 1.01},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
        {"leverage": 0.5},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    venue = PRESET["backtest"]["markets"][0]["venue"]
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"][venue]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    for legacy in ("quantity", "trade_size", "notional_fraction"):
        assert legacy not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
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
    for item in MANIFEST["limitations"] + MANIFEST["capabilities"]:
        assert len(item) <= 256


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        signal_bar_type="bar",
        _deferred_entry=(1, 1.0),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


# ---------------------------------------------------------------- risk exit / reversal


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


class _Cache:
    def __init__(self, state):
        self.state = state

    def positions_open(self, instrument_id=None, strategy_id=None):
        if not self.state["side"] or not self.state["record"]:
            return []
        return [SimpleNamespace(avg_px_open=self.state["avg"])]

    def orders_open(self, instrument_id=None, strategy_id=None):
        return [object()] if self.state["pending"] else []

    def orders_inflight(self, instrument_id=None, strategy_id=None):
        return []


class _Portfolio:
    def __init__(self, state):
        self.state = state

    def is_net_long(self, instrument_id):
        return self.state["side"] == 1

    def is_net_short(self, instrument_id):
        return self.state["side"] == -1


def _flow_stub(*, side=0, avg=100.0, pending=False, record=True, **attrs):
    calls = []
    state = {"side": side, "avg": avg, "pending": pending, "record": record}
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        cache=_Cache(state),
        portfolio=_Portfolio(state),
        state=state,
        calls=calls,
        _exit_pending=False,
        _deferred_entry=None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _qty=Mock(return_value=1.0),
    )
    stub.order_factory = SimpleNamespace(
        market=lambda **kw: SimpleNamespace(kind="market", **kw),
        stop_market=lambda **kw: SimpleNamespace(kind="stop_market", **kw),
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_has_pending', '_open',):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub


def _submitted(stub):
    return [c[1] for c in stub.calls if isinstance(c, tuple) and c[0] == "submit"]


def test_stop_uses_average_fill_with_scaled_comparison():
    pct = PRESET["strategy"]["stop_loss_pct"]
    stub = _flow_stub(side=1, avg=100.0)
    assert S._stop_hit(stub, 101.0, 100.0 - pct, is_long=True) is True
    assert S._stop_hit(stub, 101.0, 100.0 - pct + 0.01, is_long=True) is False
    stub.state["side"] = -1
    assert S._stop_hit(stub, 100.0 + pct, 99.0, is_long=False) is True
    assert S._stop_hit(stub, 100.0 + pct - 0.01, 99.0, is_long=False) is False


def test_restart_position_without_record_is_closed_not_left_unprotected():
    stub = _flow_stub(side=1, record=False)
    assert S._stop_hit(stub, 100.0, 100.0, is_long=True) is True


def test_latch_keeps_closing_until_flat_without_pending_orders():
    stub = _flow_stub(side=1, pending=True)
    stub._deferred_entry = ("side", 1.0)
    assert S._latch_exit(stub, True) is True
    assert stub.calls == ["cancel", ("close", True)]
    assert stub._exit_pending and stub._deferred_entry is None
    stub.state["side"] = 0
    assert S._latch_exit(stub, False) is True, "pending order keeps the latch"
    assert stub._exit_pending
    stub.state["pending"] = False
    assert S._latch_exit(stub, False) is False
    assert not stub._exit_pending
    assert not _submitted(stub)


def test_deferred_entry_opens_only_when_flat_and_unlatched():
    event = SimpleNamespace(instrument_id="TEST")
    stub = _flow_stub(side=1)
    stub._deferred_entry = (module.OrderSide.SELL, 100.0)
    S.on_position_closed(stub, event)
    assert not _submitted(stub), "old side still open"
    stub.state["side"] = 0
    stub._deferred_entry = (module.OrderSide.SELL, 100.0)
    stub._exit_pending = True
    S.on_position_closed(stub, event)
    assert not _submitted(stub), "risk exit latch blocks the entry"
    stub._exit_pending = False
    stub._deferred_entry = (module.OrderSide.SELL, 100.0)
    S.on_position_closed(stub, event)
    orders = _submitted(stub)
    assert len(orders) == 1 and orders[0].order_side == module.OrderSide.SELL
    stub._qty.assert_called_once_with(100.0)
    assert stub._deferred_entry is None


def _bar(*, high=100.2, low=99.8, close=100.0):
    return SimpleNamespace(high=_price(high), low=_price(low), close=_price(close),
                           volume=_price(1.0), bar_type="bar")


def _bb_stub(side, signals, *, entry=100.0, rsi=0.5, **kw):
    stub = _flow_stub(side=side, **kw)
    stub.signal_bar_type = "bar"
    stub.instrument = object()
    stub._entry_price = entry
    stub._rsi = SimpleNamespace(initialized=True, value=rsi)
    stub._advance = lambda bar, trade: signals
    for name in ("_should_exit_long", "_should_exit_short", "_average_entry"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub


def test_stop_breach_latches_and_skips_entry():
    pct = PRESET["strategy"]["stop_loss_pct"]
    stub = _bb_stub(1, (False, True))
    S.on_bar(stub, _bar(low=100.0 - pct))
    assert stub.calls == ["cancel", ("close", True)]
    assert stub._exit_pending and not _submitted(stub)
    S.on_bar(stub, _bar())
    assert stub.calls[2:] == ["cancel", ("close", True)]
    assert not _submitted(stub) and stub._deferred_entry is None


def test_flip_closes_first_and_defers_opening():
    stub = _bb_stub(-1, (True, False))
    S.on_bar(stub, _bar(close=101.0))
    assert stub.calls == [("close", True)]
    assert not _submitted(stub)
    assert stub._deferred_entry == (module.OrderSide.BUY, 101.0)


def test_take_profit_exit_plus_opposite_signal_defers_entry():
    tp = PRESET["strategy"]["profit_target_pct"]
    stub = _bb_stub(1, (False, True))
    S.on_bar(stub, _bar(close=100.0 + tp, low=100.0))
    assert stub.calls == [("close", True)]
    assert stub._deferred_entry == (module.OrderSide.SELL, 100.0 + tp)
    assert not _submitted(stub)


def test_restart_take_profit_anchor_is_average_fill():
    stub = _bb_stub(1, (False, False), entry=0.0, avg=150.0)
    S.on_bar(stub, _bar(high=150.1, low=149.9, close=150.0))
    assert stub._entry_price == 150.0 and stub.calls == []


def test_flat_signal_opens_and_pending_blocks():
    stub = _bb_stub(0, (True, False), entry=0.0, pending=True)
    S.on_bar(stub, _bar(close=102.0))
    assert not _submitted(stub)
    stub.state["pending"] = False
    S.on_bar(stub, _bar(close=102.0))
    orders = _submitted(stub)
    assert len(orders) == 1 and orders[0].order_side == module.OrderSide.BUY
    assert stub._entry_price == 102.0
