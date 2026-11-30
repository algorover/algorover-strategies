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

from strategies.vwma_fib764_rsi_mean_revert_bracket_flip import strategy as module
from strategies.vwma_fib764_rsi_mean_revert_bracket_flip.strategy import VwmaFib764RsiMeanRevertBracketFlipConfig
from strategies.vwma_fib764_rsi_mean_revert_bracket_flip.strategy import VwmaFib764RsiMeanRevertBracketFlip as S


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
    return VwmaFib764RsiMeanRevertBracketFlipConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": PRESET["strategy"]["max_total_exposure_fraction"] * 1.01},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.001},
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


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, high=100.0, low=100.0, close=100.0):
    return SimpleNamespace(high=_price(high), low=_price(low), close=_price(close),
                           volume=_price(1.0), bar_type="bar")


def _fib_stub(side=0, *, entry=0.0, target=0.0, avg=100.0, record=True, pending=False,
              signals=(False, False, 90.0, 110.0), bands=True):
    calls = []
    state = {"side": side, "avg": avg, "record": record, "pending": pending}
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        signal_bar_type="bar",
        instrument=object(),
        _entry_price=entry,
        _exit_target=target,
        _exit_pending=False,
        calls=calls,
        state=state,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _qty=Mock(return_value=1.0),
        _advance=lambda bar, trade: signals,
        _bands=lambda: (1, 2, 3, 4, 5) if bands else None,
    )
    stub.portfolio = SimpleNamespace(
        is_net_long=lambda ident: state["side"] == 1,
        is_net_short=lambda ident: state["side"] == -1,
    )
    stub.cache = SimpleNamespace(
        positions_open=lambda instrument_id=None, strategy_id=None: (
            [SimpleNamespace(avg_px_open=state["avg"])] if state["side"] and state["record"] else []),
        orders_open=lambda instrument_id=None, strategy_id=None: [object()] if state["pending"] else [],
        orders_inflight=lambda instrument_id=None, strategy_id=None: [],
    )
    stub.order_factory = SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw))
    for name in ("_latch_exit", "_has_pending", "_exit_hit", "_average_entry", "_enter"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub


def _subs(stub):
    return [c[1] for c in stub.calls if isinstance(c, tuple) and c[0] == "submit"]


@pytest.mark.parametrize("side,bar", [
    (1, _bar(low=100.0 - PRESET["strategy"]["stop_loss_pct"])),
    (-1, _bar(high=100.0 + PRESET["strategy"]["stop_loss_pct"])),
])
def test_percent_stop_latches_reduce_only_close_until_flat(side, bar):
    stub = _fib_stub(side, entry=100.0, target=0.0, pending=True)
    S.on_bar(stub, bar)
    assert stub.calls == ["cancel", ("close", True)]
    assert stub._exit_pending and stub._entry_price == 0.0
    S.on_bar(stub, _bar())
    assert stub.calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "pending order keeps the latch"
    stub.state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    assert not _subs(stub)


def test_stop_boundary_is_not_hit_inside_band():
    pct = PRESET["strategy"]["stop_loss_pct"]
    stub = _fib_stub(1, entry=100.0)
    assert S._exit_hit(stub, 100.0, 100.0 - pct + 0.001, is_long=True) is False
    assert S._exit_hit(stub, 100.0, 100.0 - pct, is_long=True) is True


def test_band_target_exit_latches():
    stub = _fib_stub(1, entry=100.0, target=100.05)
    S.on_bar(stub, _bar(high=100.06))
    assert stub.calls == ["cancel", ("close", True)]


def test_restart_rebuilds_stop_from_average_fill_and_target_from_band():
    stub = _fib_stub(1, entry=0.0, avg=200.0, signals=(False, False, 190.0, 210.0))
    S.on_bar(stub, _bar(high=200.1, low=199.9, close=200.0))
    assert stub.calls == []
    assert stub._entry_price == 200.0 and stub._exit_target == 190.0


def test_restart_without_position_record_is_closed():
    stub = _fib_stub(1, entry=0.0, record=False)
    S.on_bar(stub, _bar())
    assert stub.calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_entry_only_from_flat_and_sets_anchor_on_success():
    stub = _fib_stub(1, entry=100.0, signals=(False, True, 90.0, 110.0))
    S.on_bar(stub, _bar())
    assert not _subs(stub), "no reversal while a position is open"
    stub = _fib_stub(0, signals=(True, False, 90.0, 110.0))
    S.on_bar(stub, _bar(close=80.0))
    orders = _subs(stub)
    assert len(orders) == 1 and orders[0].order_side == module.OrderSide.BUY
    assert stub._entry_price == 80.0 and stub._exit_target == 90.0
    stub = _fib_stub(0, signals=(True, False, 90.0, 110.0))
    stub._qty = Mock(return_value=None)
    S.on_bar(stub, _bar(close=80.0))
    assert stub._entry_price == 0.0


def test_pending_order_blocks_entry():
    stub = _fib_stub(0, pending=True, signals=(True, False, 90.0, 110.0))
    S.on_bar(stub, _bar())
    assert not _subs(stub)
