import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ibex import Ibex, IbexConfig
from strategies.ibex import strategy as module
from strategies.ibex.strategy import _short_stop_hit

PACKAGE = Path(__file__).resolve().parents[1]
DAY = 86_400_000_000_000


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides) -> IbexConfig:
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IbexConfig(**cfg)


def test_preset_constructs_and_resolves_daily_signal():
    strategy = Ibex(_config())
    assert strategy.composite_bar_type is not None
    assert "1-DAY" in str(strategy.signal_bar_type)


def test_indicator_updates_keep_bounded_history():
    strategy = Ibex(_config())
    bar_type = strategy.signal_bar_type
    for i in range(30):
        px = Price.from_str(f"{100 + i % 5}.0")
        strategy._update_indicators(Bar(bar_type, px, px, px, px, Quantity.from_str("1"), i * DAY, i * DAY))
    assert len(strategy._recent_closes) == strategy.config.breakdown_period + 1
    assert strategy.atr.initialized and strategy.exit_ema.initialized


# --- Strategy Refactor V3 contract -------------------------------------------------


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
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Ibex._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ibex"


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
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_short_stop_uses_actual_average_fill_and_fails_closed():
    assert not _short_stop_hit(100.0, 114.99, 15.0)
    assert _short_stop_hit(100.0, 115.0, 15.0)
    assert _short_stop_hit(None, 50.0, 15.0)


# --- on_bar stop, latch and entry gating ---------------------------------------------


def _bar_stub(*, short=True, pending=False, avg=100.0, best_close=None):
    calls = []
    state = {"short": short, "pending": pending}
    cfg = SimpleNamespace(**{**_preset()["strategy"], "instrument_id": "TEST"})
    stub = SimpleNamespace(
        id="S", config=cfg, instrument=object(), _exit_pending=False, _best_close=best_close,
        _recent_closes=[200.0] * 10,
        atr=SimpleNamespace(initialized=True, value=1.0),
        exit_ema=SimpleNamespace(initialized=True, value=500.0),
        _is_signal_bar=lambda bar: True, _update_indicators=lambda bar: None,
        portfolio=SimpleNamespace(is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not state["short"]),
        cache=SimpleNamespace(
            positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg)] if state["short"] else [],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_short=Mock(),
    )
    for name in ("_stop_required", "_has_pending"):
        setattr(stub, name, MethodType(getattr(Ibex, name), stub))
    return stub, calls, state


def _bar(close, high):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high))


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    stub, calls, state = _bar_stub(best_close=100.0)
    Ibex.on_bar(stub, _bar(110.0, 115.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    Ibex.on_bar(stub, _bar(100.0, 101.0))  # still short: latch keeps closing
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    state.update(short=False, pending=True)
    Ibex.on_bar(stub, _bar(50.0, 51.0))  # flat but order pending: wait
    assert calls[-1] == "cancel" and stub._exit_pending
    state["pending"] = False
    Ibex.on_bar(stub, _bar(50.0, 51.0))
    assert not stub._exit_pending
    stub._enter_short.assert_not_called()


def test_restored_short_without_trailing_state_is_protected_by_stop():
    stub, calls, _ = _bar_stub(best_close=None, avg=100.0)
    Ibex.on_bar(stub, _bar(112.0, 115.5))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_below_stop_keeps_signal_logic_and_never_adds():
    stub, calls, _ = _bar_stub(best_close=100.0)
    Ibex.on_bar(stub, _bar(101.0, 114.0))  # no stop, no bounce (3 ATR), below EMA
    assert calls == [] and not stub._exit_pending
    stub._enter_short.assert_not_called()


def test_pending_order_blocks_entry_and_flat_breakdown_enters():
    stub, calls, _ = _bar_stub(short=False, pending=True)
    Ibex.on_bar(stub, _bar(150.0, 151.0))
    stub._enter_short.assert_not_called()
    stub, calls, _ = _bar_stub(short=False)
    Ibex.on_bar(stub, _bar(150.0, 151.0))
    stub._enter_short.assert_called_once_with(150.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ibex(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = IbexConfig.parse(json.dumps(preset["strategy"]))
    strategy = Ibex(config)
    venue = preset["backtest"]["venues"]["OKX"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True and profile["benchmark_directionality"] == "long_short"
    # Source sizing: notional_fraction 0.95 of equity.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
