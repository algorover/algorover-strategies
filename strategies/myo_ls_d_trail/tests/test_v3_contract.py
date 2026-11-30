"""Strategy Refactor V3 managed-sizing contract tests for this package."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.myo_ls_d_trail import strategy as module
from strategies.myo_ls_d_trail.strategy import MyoLsDTrail, MyoLsDTrailConfig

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
        result = MyoLsDTrail._qty(stub, 100.0)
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
    config = MyoLsDTrailConfig.parse(json.dumps(_preset()))
    strategy = MyoLsDTrail(config)
    assert str(strategy.config.instrument_id) == _preset()["instrument_id"]
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0


def test_invalid_envelope_rejected():
    preset = dict(_preset())
    preset["max_total_exposure_fraction"] = preset["order_fraction"] / 2
    with pytest.raises(ValueError, match="exposure envelope"):
        MyoLsDTrail(MyoLsDTrailConfig.parse(json.dumps(preset)))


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


# --- behaviour: loss stop, exit latch, close-then-open flip, restart -------------------

from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402

from nautilus_trader.model.enums import OrderSide  # noqa: E402


def _behaviour(*, side: int, avg: float | None = 100.0, pending: bool = False, signals=None, **cfg):
    calls = []
    state = {"side": side, "pending": pending}
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), **cfg}), id="S", signal_bar_type="BAR",
        instrument=object(), _exit_pending=False, _deferred_entry=None,
        daily_bar_type="DAILY",
        _update_signal=lambda *a, **k: signals,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0,
                                  is_flat=lambda i: state["side"] == 0),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["side"] and avg is not None else [])),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open_or_defer"):
        setattr(stub, name, MethodType(getattr(MyoLsDTrail, name), stub))
    return stub, calls, state


def _bar(high: float, low: float, close: float = 100.0):
    return SimpleNamespace(bar_type="BAR", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close), ts_event=10**18)


def test_long_stop_from_average_fill_latches_reduce_only_close():
    stub, calls, state = _behaviour(side=1, signals={"long_open": True, "short_open": False, "close_long": False, "close_short": False})
    MyoLsDTrail.on_bar(stub, _bar(high=95.0, low=50.0))
    assert calls[:2] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter.assert_not_called()
    state["side"] = 0
    state["pending"] = True
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    assert stub._exit_pending and calls[-1] == "cancel"
    state["pending"] = False
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_stop_boundary_long_and_short_from_average_fill():
    pct = _preset()["stop_loss_pct"]
    stub, _, _ = _behaviour(side=1)
    assert stub._stop_hit(100.0, 100.0 - pct, is_long=True)
    assert not stub._stop_hit(100.0, 100.0 - pct + 0.01, is_long=True)
    stub, _, _ = _behaviour(side=-1)
    assert stub._stop_hit(100.0 + pct, 100.0, is_long=False)
    assert not stub._stop_hit(100.0 + pct - 0.01, 100.0, is_long=False)


def test_restart_without_position_record_fails_closed():
    stub, calls, _ = _behaviour(side=1, avg=None)
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    assert calls[:2] == ["cancel", ("close", True)] and stub._exit_pending


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _behaviour(side=-1, signals={"long_open": True, "short_open": False, "close_long": False, "close_short": False})
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0, close=100.0))
    assert ("close", True) in calls
    stub._enter.assert_not_called()
    assert stub._deferred_entry is not None and stub._deferred_entry[0] == OrderSide.BUY
    state["side"] = 0
    MyoLsDTrail.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._enter.assert_called_once()
    assert stub._enter.call_args.args[0] == OrderSide.BUY


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, _, state = _behaviour(side=-1, signals={"long_open": True, "short_open": False, "close_long": False, "close_short": False})
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    state["pending"] = True
    state["side"] = 0
    MyoLsDTrail.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._enter.assert_not_called()
    assert stub._deferred_entry is None
    stub, _, state = _behaviour(side=-1, signals={"long_open": True, "short_open": False, "close_long": False, "close_short": False})
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    MyoLsDTrail.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._enter.assert_not_called()  # still short: never open against a live position


def test_invalid_stop_rejected():
    preset = dict(_preset())
    preset["stop_loss_pct"] = 0.01
    with pytest.raises(ValueError, match="stop_loss_pct"):
        MyoLsDTrail(MyoLsDTrailConfig.parse(json.dumps(preset)))


def test_same_bar_close_and_reentry_is_deferred_without_duplicate_close():
    signals = {"long_open": True, "short_open": False, "close_long": True, "close_short": False}
    stub, calls, state = _behaviour(side=1, signals=signals)
    MyoLsDTrail.on_bar(stub, _bar(high=101.0, low=99.0))
    assert calls == [("close", True)]
    stub._enter.assert_not_called()
    state["side"] = 0
    MyoLsDTrail.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._enter.assert_called_once_with(OrderSide.BUY, 100.0)
