"""Strategy Refactor V3 contract tests for dynamic_moving_average_trend."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_moving_average_trend import strategy as module
from strategies.dynamic_moving_average_trend.strategy import (
    DynamicMovingAverageTrend as Strategy,
    DynamicMovingAverageTrendConfig as Config,
)

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dynamic-moving-average-trend"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return NS(config=NS(**cfg), portfolio=object(), cache=object(),
              instrument=NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                            make_qty=lambda raw, round_down: int(raw * 100) / 100))


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = NS(current_equity=equity or stub.config.initial_capital,
                  current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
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
    return Config(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.5}, {"max_total_exposure_fraction": 1.5},
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5}, {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0}, {"hull_variation": "Sma"},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    cfg = Strategy(_config()).config
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    # Former notional_fraction 1.0 of the account balance at venue leverage 1 (ruling: >= 0.84).
    assert cfg.leverage == 1.0 and cfg.order_fraction == 0.95
    assert cfg.max_total_exposure_fraction == 1.0 and cfg.max_equivalent_leverage == 10.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for d in definitions.values():
        assert set(d) <= allowed
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert all(len(text) <= 256 for text in manifest["limitations"])


# Behaviour stubs -----------------------------------------------------------------

BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return NS(as_double=lambda: value)


def _bar(high, low, close):
    return NS(bar_type=BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
              open=_px(close), ts_event=0)


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, signals=None):
    calls = []
    state = {"positions": [NS(avg_px_open=avg_px_open)] if (long or short) else [],
             "pending": pending}
    stub = NS(
        id="S-1", instrument=object(), signal_bar_type=BAR_TYPE,
        config=NS(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        _advance=lambda bar: signals,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_guard", "_stop_required", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    assert module._stop_breached(100.0, 101.0, 90.0, 10.0, is_long=True)
    assert not module._stop_breached(100.0, 101.0, 90.01, 10.0, is_long=True)
    assert module._stop_breached(100.0, 110.0, 99.0, 10.0, is_long=False)
    assert module._stop_breached(None, 101.0, 99.0, 10.0, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_on_bar_stop_latches_reduce_only_without_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, signals=1)
    Strategy.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_latched_exit_keeps_closing_on_next_bar_and_blocks_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, signals=1)
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_unexpected_short_is_closed_reduce_only():
    stub, calls, _ = _stub(short=True, signals=1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_signal_entry_exit_and_pending_guard():
    stub, calls, _ = _stub(signals=1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, signals=-1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, signals=1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _stub(signals=-1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _stub(pending=True, signals=1)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []
