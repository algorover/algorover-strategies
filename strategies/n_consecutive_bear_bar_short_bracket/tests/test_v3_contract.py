"""Strategy Refactor V3 managed-sizing contract tests for this package."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.n_consecutive_bear_bar_short_bracket import strategy as module
from strategies.n_consecutive_bear_bar_short_bracket.strategy import NConsecutiveBearBarShortBracket, NConsecutiveBearBarShortBracketConfig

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
        result = NConsecutiveBearBarShortBracket._qty(stub, 100.0)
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
    config = NConsecutiveBearBarShortBracketConfig.parse(json.dumps(_preset()))
    strategy = NConsecutiveBearBarShortBracket(config)
    assert str(strategy.config.instrument_id) == _preset()["instrument_id"]
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0


def test_invalid_envelope_rejected():
    preset = dict(_preset())
    preset["max_total_exposure_fraction"] = preset["order_fraction"] / 2
    with pytest.raises(ValueError, match="exposure envelope"):
        NConsecutiveBearBarShortBracket(NConsecutiveBearBarShortBracketConfig.parse(json.dumps(preset)))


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


# --- behaviour: entry_stop_loss_pct from the average fill, exit latch, restart -------

from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402

SIDE = -1  # +1 long-only package, -1 short-only package


def _behaviour(*, in_pos: bool, avg: float | None = 100.0, pending: bool = False):
    calls = []
    state = {"in": in_pos, "pending": pending}
    stub = SimpleNamespace(
        config=NConsecutiveBearBarShortBracketConfig.parse(json.dumps(_preset())), id="S", _exit_pending=False,
        _prev_open=None, _prev_close=None, _counter=0, _pos_price=0.0,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["in"] and SIDE > 0,
                                  is_net_short=lambda i: state["in"] and SIDE < 0,
                                  is_flat=lambda i: not state["in"]),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["in"] and avg is not None else [])),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_short=Mock(),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(NConsecutiveBearBarShortBracket, name), stub))
    return stub, calls, state


def _bar(high: float, low: float, close: float = 100.0):
    return SimpleNamespace(open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _adverse(pct: float) -> tuple[float, float]:
    """(high, low) of a bar that moves pct percent against the position."""
    return (100.0 + pct, 99.9) if SIDE < 0 else (100.1, 100.0 - pct)


def test_stop_boundary_uses_actual_average_fill():
    stub, _, _ = _behaviour(in_pos=True)
    pct = _preset()["entry_stop_loss_pct"]
    price = 100.0 + pct if SIDE < 0 else 100.0 - pct
    nudge = -0.01 if SIDE < 0 else 0.01
    assert stub._stop_hit(price)
    assert not stub._stop_hit(price + nudge)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    stub, calls, state = _behaviour(in_pos=True)
    high, low = _adverse(50.0)
    NConsecutiveBearBarShortBracket._advance(stub, _bar(high, low), trade=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["in"] = False
    state["pending"] = True
    NConsecutiveBearBarShortBracket._advance(stub, _bar(100.1, 99.9), trade=True)
    assert stub._exit_pending and calls[-1] == "cancel"
    state["pending"] = False
    NConsecutiveBearBarShortBracket._advance(stub, _bar(100.1, 99.9), trade=True)
    assert not stub._exit_pending
    stub._enter_short.assert_not_called()


def test_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _behaviour(in_pos=True, avg=None)
    NConsecutiveBearBarShortBracket._advance(stub, _bar(100.1, 99.9), trade=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_restart_position_with_record_keeps_source_exit_path():
    stub, calls, _ = _behaviour(in_pos=True, avg=100.0)
    NConsecutiveBearBarShortBracket._advance(stub, _bar(100.1, 99.9), trade=True)
    # no anchor recovered from history: the source closes reduce-only (pos == 0)
    assert calls == [("close", True)] and not stub._exit_pending


def test_invalid_stops_rejected():
    for key, value in (("entry_stop_loss_pct", 0.01), ("stop_loss_pct", 1.5)):
        preset = dict(_preset())
        preset[key] = value
        with pytest.raises(ValueError):
            NConsecutiveBearBarShortBracket(NConsecutiveBearBarShortBracketConfig.parse(json.dumps(preset)))
