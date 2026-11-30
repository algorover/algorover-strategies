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
from nautilus_trader.model.enums import OrderSide

from strategies.inertia_rvi_ema_stance_flip import strategy as module
from strategies.inertia_rvi_ema_stance_flip.strategy import InertiaRviEmaStanceFlipConfig as Config
from strategies.inertia_rvi_ema_stance_flip.strategy import InertiaRviEmaStanceFlip as S


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
SIZE = S._qty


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
        result = SIZE(stub, price)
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
    full = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    expected = cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    half = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert half == pytest.approx(full / 2, abs=0.01)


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
    return Config(**{**PRESET["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    venue = next(iter(PRESET["backtest"]["venues"].values()))
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert "notional_fraction" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert list(definitions) == list(PRESET["strategy"])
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
    for text in MANIFEST["limitations"] + MANIFEST["capabilities"]:
        assert len(text) <= 256


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        signal_bar_type="bar",
        _deferred_entry=("x", 1.0),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


# --------------------------------------------------------------------------- flow

def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, open_=100.0, high=100.2, low=99.8, close=100.0, bar_type="bar"):
    return SimpleNamespace(
        bar_type=bar_type, open=_price(open_), high=_price(high), low=_price(low),
        close=_price(close), volume=_price(1.0), ts_event=0,
    )


class _Env:
    def __init__(self, side=0, avg=100.0, pending=False, record=True):
        self.side, self.avg, self.pending, self.record = side, avg, pending, record
        self.calls = []

    # portfolio
    def is_net_long(self, ident):
        return self.side == 1

    def is_net_short(self, ident):
        return self.side == -1

    # cache
    def positions_open(self, instrument_id=None, strategy_id=None):
        if not self.side or not self.record:
            return []
        return [SimpleNamespace(avg_px_open=self.avg, is_long=self.side == 1,
                                is_short=self.side == -1, quantity=_price(1.0))]

    def orders_open(self, instrument_id=None, strategy_id=None):
        return [SimpleNamespace(is_reduce_only=False)] if self.pending else []

    def orders_inflight(self, instrument_id=None, strategy_id=None):
        return []


def _flow_stub(env, advance, names, **attrs):
    stub = SimpleNamespace(
        id="strategy",
        config=_config(),
        signal_bar_type="bar",
        instrument=SimpleNamespace(price_increment=0.01),
        portfolio=env,
        cache=env,
        cancel_all_orders=lambda ident: env.calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: env.calls.append(("close", reduce_only)),
        _enter=Mock(),
        _advance=lambda bar, trade: advance(),
        **attrs,
    )
    for name in names:
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub


FLIP = ["_stop_hit", "_latch_exit", "_has_pending", "_is_flat", "on_position_closed"]


def _stub(env, possig):
    return _flow_stub(env, lambda: possig, FLIP, _exit_pending=False, _deferred_entry=None)


def test_stop_breach_from_average_entry_uses_scaled_comparison():
    env = _Env(side=1, avg=100.0)
    stub = _stub(env, None)
    assert S._stop_hit(stub, 101.0, 95.01, is_long=True) is False
    assert S._stop_hit(stub, 101.0, 95.0, is_long=True) is True
    env.side = -1
    assert S._stop_hit(stub, 104.99, 99.0, is_long=False) is False
    assert S._stop_hit(stub, 105.0, 99.0, is_long=False) is True


def test_restart_without_position_record_closes_through_latch():
    env = _Env(side=1, record=False)
    stub = _stub(env, 1)
    S.on_bar(stub, _bar())
    assert env.calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub._enter.assert_not_called()


def test_stop_latch_keeps_closing_until_flat_without_entry():
    env = _Env(side=1, avg=100.0)
    stub = _stub(env, 1)
    S.on_bar(stub, _bar(low=94.0))
    assert env.calls == ["cancel", ("close", True)] and stub._exit_pending
    S.on_bar(stub, _bar())  # no longer breached but latched: close again
    assert env.calls[2:] == ["cancel", ("close", True)]
    env.side, env.pending = 0, True
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "latch holds while an order is pending"
    stub._enter.assert_not_called()
    env.pending = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    env = _Env(side=1, avg=100.0)
    stub = _stub(env, -1)
    S.on_bar(stub, _bar())
    assert env.calls == [("close", True)]
    stub._enter.assert_not_called()
    event = SimpleNamespace(instrument_id=stub.config.instrument_id)
    S.on_position_closed(stub, event)  # position still reported open
    stub._enter.assert_not_called()
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    env.side = 0
    S.on_position_closed(stub, event)
    stub._enter.assert_called_once_with(OrderSide.SELL, 100.0)


def test_flat_entry_waits_for_pending_order():
    env = _Env(side=0, pending=True)
    stub = _stub(env, 1)
    S.on_bar(stub, _bar())
    stub._enter.assert_not_called()
    env.pending = False
    S.on_bar(stub, _bar())
    stub._enter.assert_called_once_with(OrderSide.BUY, 100.0)
