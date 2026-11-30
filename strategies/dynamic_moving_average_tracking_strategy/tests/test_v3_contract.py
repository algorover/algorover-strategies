"""Strategy Refactor V3 contract tests for dynamic_moving_average_tracking_strategy."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_moving_average_tracking_strategy import strategy as module
from strategies.dynamic_moving_average_tracking_strategy.strategy import (
    DynamicMovingAverageTracking as Strategy,
    DynamicMovingAverageTrackingConfig as Config,
)

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dynamic-moving-average-tracking-strategy"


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
    {"stop_loss_pct": 100.0}, {"allow_buy": False, "allow_sell": False},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    cfg = Strategy(_config()).config
    venue = preset["backtest"]["venues"]["BINANCE"]
    venue.setdefault("default_leverage", 1.0)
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

from nautilus_trader.model.enums import OrderSide as Side

BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return NS(as_double=lambda: value)


def _bar(high, low, close):
    return NS(bar_type=BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
              open=_px(close), ts_event=0)


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, state=None,
          allow_sell=False):
    calls = []
    st = {"positions": [NS(avg_px_open=avg_px_open, quantity=_px(1.0))] if (long or short) else [],
          "pending": pending}
    stub = NS(
        id="S-1", instrument=NS(multiplier=1.0), signal_bar_type=BAR_TYPE,
        config=NS(**{**_preset()["strategy"], "instrument_id": INSTRUMENT,
                     "allow_sell": allow_sell}),
        portfolio=NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=NS(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: st["pending"],
        _update_state=lambda bar: state,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_guard", "_stop_required", "_latch_exit", "_is_flat", "_handle_signal",
                 "_open_position", "_open_profit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


LONG_STATE = {"previous_ma": 99.0, "previous_stop": 100.0, "moving_average": 102.0,
              "trailing_stop": 101.0, "source": 103.0}
SHORT_STATE = {"previous_ma": 101.0, "previous_stop": 100.0, "moving_average": 98.0,
               "trailing_stop": 99.0, "source": 97.0}


def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    assert module._stop_breached(100.0, 101.0, 90.0, 10.0, is_long=True)
    assert not module._stop_breached(100.0, 101.0, 90.01, 10.0, is_long=True)
    assert module._stop_breached(100.0, 110.0, 99.0, 10.0, is_long=False)
    assert not module._stop_breached(100.0, 109.99, 99.0, 10.0, is_long=False)
    assert module._stop_breached(None, 101.0, 99.0, 10.0, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    st["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_on_bar_stop_latches_reduce_only_without_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0, state=LONG_STATE, allow_sell=True)
    Strategy.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_flat_long_signal_enters_and_same_side_or_pending_does_not():
    stub, calls, _ = _stub(state=LONG_STATE)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", Side.BUY, 100.0)]
    stub, calls, _ = _stub(long=True, state=LONG_STATE)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _stub(pending=True, state=LONG_STATE)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_disabled_short_signal_only_closes_long():
    stub, calls, _ = _stub(long=True, state=SHORT_STATE)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _stub(long=True, state=SHORT_STATE, allow_sell=True)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (Side.SELL, 100.0)
    st["positions"] = []
    Strategy.on_position_closed(stub, NS(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", Side.SELL, 100.0) and stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, state=SHORT_STATE, allow_sell=True)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    Strategy.on_position_closed(stub, NS(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, st = _stub(long=True, state=SHORT_STATE, allow_sell=True)
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    st["positions"], st["pending"] = [], True
    Strategy.on_position_closed(stub, NS(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_source_dollar_stop_still_closes_reduce_only():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, state=LONG_STATE)
    stub.config.stop_loss = 5.0
    Strategy.on_bar(stub, _bar(101.0, 94.0, 94.0))
    assert calls == [("close", INSTRUMENT, True)]
