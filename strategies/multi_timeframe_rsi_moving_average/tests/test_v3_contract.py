"""Strategy Refactor V3 managed-sizing contract tests for this package."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.multi_timeframe_rsi_moving_average import strategy as module
from strategies.multi_timeframe_rsi_moving_average.strategy import MultiTimeframeRsiMovingAverage, MultiTimeframeRsiMovingAverageConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


def _full_preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _preset() -> dict:
    return _full_preset()["strategy"]


def _stub(**overrides):
    cfg = {**_preset(), **overrides}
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
        result = MultiTimeframeRsiMovingAverage._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache,
                                   [stub.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _stub(leverage=leverage, max_equivalent_leverage=max(leverage, _preset()["max_equivalent_leverage"]))
    c = stub.config
    quantity = _size(stub)
    expected = c.initial_capital * leverage * c.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    stub = _stub()
    c = stub.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not reads & {"balance_total", "balance_free", "account_for_venue"}


def test_preset_loads_into_config_class():
    config = MultiTimeframeRsiMovingAverageConfig.parse(json.dumps(_preset()))
    strategy = MultiTimeframeRsiMovingAverage(config)
    assert str(strategy.config.instrument_id) == _preset()["instrument_id"]
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0


def test_invalid_envelope_rejected():
    preset = dict(_preset())
    preset["max_total_exposure_fraction"] = preset["order_fraction"] / 2
    with pytest.raises(ValueError, match="exposure envelope"):
        MultiTimeframeRsiMovingAverage(MultiTimeframeRsiMovingAverageConfig.parse(json.dumps(preset)))


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    full = _full_preset()
    preset = full["strategy"]
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    for venue in full["backtest"]["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue.get("default_leverage", 1.0) == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    assert preset["max_equivalent_leverage"] >= preset["leverage"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


# --- behaviour: backstop stop, swing-exit latch, close-then-open flip, restart -------

from collections import deque  # noqa: E402
from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402


def _behaviour(*, side: int, avg: float | None = 100.0, pending: bool = False, direction: int = 0):
    calls = []
    state = {"side": side, "pending": pending}
    config = MultiTimeframeRsiMovingAverageConfig.parse(json.dumps(_preset()))
    stub = SimpleNamespace(
        config=config, id="S", _exit_pending=False, _deferred_entry=None,
        _position_direction=direction, _entry_price=None, _entry_extreme=None,
        _stop_price=None, _take_profit_price=None, _pending_entry_price=None, _atr=None,
        _bars=deque([(100.0, 101.0, 99.0, 100.0)] * 30, maxlen=200), _k_values=deque(),
        _update_indicators=Mock(), _current_d=lambda: None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["side"] and avg is not None else [])),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=Mock(),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_sync_position", "_set_exit_levels",
                 "_clear_exit_state", "_exit_triggered", "_apply_signal"):
        setattr(stub, name, MethodType(getattr(MultiTimeframeRsiMovingAverage, name), stub))
    return stub, calls, state


def _bar(high: float, low: float, close: float = 100.0):
    return SimpleNamespace(open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_restart_snapshots_exit_levels_from_avg_px_open():
    stub, calls, _ = _behaviour(side=1, avg=120.0)
    stub._atr = 5.0
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(121.0, 119.0, 120.0), trade=True)
    assert stub._position_direction == 1 and stub._entry_price == 120.0
    assert stub._stop_price == pytest.approx(99.0 - 10.0)  # swing low 99 - ATR/5 x 10
    assert calls == []


def test_restart_without_position_record_is_closed_by_latch():
    stub, calls, _ = _behaviour(side=1, avg=None)
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(101.0, 99.0), trade=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_backstop_stop_latches_until_flat_without_pending():
    stub, calls, state = _behaviour(side=1, avg=100.0, direction=1)
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(95.0, 90.0, 92.0), trade=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["side"] = 0
    state["pending"] = True
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(101.0, 99.0), trade=True)
    assert stub._exit_pending and calls[-1] == "cancel"
    state["pending"] = False
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(101.0, 99.0), trade=True)
    assert not stub._exit_pending
    stub._open.assert_not_called()


def test_backstop_boundary_long_and_short():
    stub, _, _ = _behaviour(side=1)
    assert stub._stop_hit(100.0, 90.0, is_long=True)
    assert not stub._stop_hit(100.0, 90.01, is_long=True)
    stub, _, _ = _behaviour(side=-1)
    assert stub._stop_hit(110.0, 100.0, is_long=False)
    assert not stub._stop_hit(109.99, 100.0, is_long=False)


def test_swing_exit_uses_the_latch():
    stub, calls, _ = _behaviour(side=1, avg=100.0, direction=1)
    stub._stop_price, stub._take_profit_price, stub._entry_price = 95.0, 105.0, 100.0
    MultiTimeframeRsiMovingAverage._process_bar(stub, _bar(101.0, 94.5, 96.0), trade=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _behaviour(side=-1)
    stub._apply_signal(1, 100.0)
    assert calls == [("close", True)] and stub._deferred_entry == (1, 100.0)
    stub._open.assert_not_called()
    state["side"] = 0
    MultiTimeframeRsiMovingAverage.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._open.assert_called_once_with(1, 100.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, _, state = _behaviour(side=-1)
    stub._apply_signal(1, 100.0)
    MultiTimeframeRsiMovingAverage.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._open.assert_not_called()
    stub._apply_signal(1, 100.0)
    state["side"], state["pending"] = 0, True
    MultiTimeframeRsiMovingAverage.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._open.assert_not_called()


def test_invalid_stop_rejected():
    preset = dict(_preset())
    preset["stop_loss_pct"] = 0.01
    with pytest.raises(ValueError, match="stop_loss_pct"):
        MultiTimeframeRsiMovingAverage(MultiTimeframeRsiMovingAverageConfig.parse(json.dumps(preset)))


def test_invalid_swing_stop_expander_rejected():
    preset = dict(_preset())
    preset["stop_loss_expander"] = 0.05
    with pytest.raises(ValueError, match="stop_loss_expander"):
        MultiTimeframeRsiMovingAverage(MultiTimeframeRsiMovingAverageConfig.parse(json.dumps(preset)))
