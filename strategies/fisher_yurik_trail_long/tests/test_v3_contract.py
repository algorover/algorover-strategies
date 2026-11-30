"""Strategy Refactor V3 contract tests: managed sizing, exposure cap, loss exit and latch."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fisher_yurik_trail_long import strategy as strategy_module
from strategies.fisher_yurik_trail_long.strategy import FisherYurikTrailLong, FisherYurikTrailLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "fisher-yurik-trail-long"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


INSTRUMENT = _preset()["strategy"]["instrument_id"]
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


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
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = FisherYurikTrailLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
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
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FisherYurikTrailLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"trail_offset_pct": 0.05}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FisherYurikTrailLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FisherYurikTrailLong(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name or "loss" in name:
            if definition["value_type"] in ("number", "integer"):
                assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, *, open_=None, ts=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close if open_ is None else open_), ts_event=ts, ts_init=ts)

def _stub(*, long=False, pending=False, avg_px_open=100.0, positions=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if long else [])
             if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _entry_price=0.0, _trail_active=False, _trail_peak=0.0, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("on_bar", "_latch_exit", "_open_position", "_stop_hit", "_manage_exit",
                 "_reset_trade"):
        setattr(stub, name, MethodType(getattr(FisherYurikTrailLong, name), stub))
    return stub, calls, state


def _run(stub, high, low, close, signal=None):
    stub._advance = lambda bar, trade: signal
    stub.on_bar(_market_bar(high, low, close))


def test_signal_enters_long_when_flat():
    stub, calls, _ = _stub()
    _run(stub, 101.0, 99.0, 100.0, signal=True)
    assert calls == [("enter", 100.0)] and stub._entry_price == pytest.approx(102.0)


def test_stop_loss_boundary_from_average_entry_latches():
    stub, calls, state = _stub(long=True, avg_px_open=100.0)
    stub._entry_price = 102.0
    _run(stub, 101.0, 90.01, 95.0, signal=True)
    assert calls == []
    _run(stub, 101.0, 90.0, 95.0, signal=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    _run(stub, 101.0, 99.0, 100.0, signal=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 101.0, 99.0, 100.0, signal=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_profit_armed_trail_exit_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    stub._entry_price = 102.0
    stub._trail_peak = 100.0
    _run(stub, 110.0, 106.0, 108.0)
    assert stub._trail_active and calls == []
    _run(stub, 112.0, 103.1, 105.0)
    assert calls == []
    _run(stub, 112.0, 103.0, 105.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_and_trail_reference_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _run(stub, 201.0, 199.0, 200.0)
    assert calls == [] and stub._entry_price == pytest.approx(204.0) and not stub._trail_active
    _run(stub, 201.0, 180.0, 185.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, positions=[])
    _run(stub2, 101.0, 99.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls2


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    stub._entry_price = 102.0
    _run(stub, 101.0, 99.0, 100.0, signal=True)
    stub2, calls2, _ = _stub(pending=True)
    _run(stub2, 101.0, 99.0, 100.0, signal=True)
    assert calls == [] and calls2 == []
