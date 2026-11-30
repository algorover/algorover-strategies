"""Strategy Refactor V3 contract tests (managed sizing, flip, loss exit, latch)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hp_vwap_contour_long import strategy as strategy_module
from strategies.hp_vwap_contour_long.strategy import HpVwapContourLong, HpVwapContourLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "hp-vwap-contour-long"
INSTRUMENT = "INSTR"
STOP = None


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = HpVwapContourLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    frac = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 1.0 * frac / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(100000.0 * 2.0 * frac / (100.0 * 2.0), abs=0.01)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, long=False, pending=False, open_positions=None, stop=0.0, target=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_mult=1.0, risk_reward=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _stop_price=stop, _target_price=target,
        _atr=SimpleNamespace(value=2.0), _lows=[97.0, 98.0],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price)) or state.get("submit", True)
    for name in ("_act", "_bracket_hit", "_clear_brackets", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(HpVwapContourLong, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entry_sets_atr_bracket_only_when_submitted():
    stub, calls, state = _stub()
    stub._act(True, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    # low 99 > prior low 97 -> stop = 97 - 2 = 95, target = 100 + 5.
    assert stub._stop_price == 95.0 and stub._target_price == 105.0
    stub2, _, state2 = _stub()
    state2["submit"] = False
    stub2._act(True, _bar(101.0, 99.0, 100.0))
    assert stub2._stop_price == 0.0 and stub2._target_price == 0.0


def test_stop_touch_closes_reduce_only_and_latches_without_reentry():
    stub, calls, _ = _stub(long=True, stop=95.0, target=105.0)
    stub._act(True, _bar(101.0, 95.01, 100.0))
    assert calls == []
    stub._act(True, _bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_target_touch_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=95.0, target=105.0)
    stub._act(False, _bar(105.0, 100.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_bracket_state_or_record_closes_via_latch():
    stub, calls, _ = _stub(long=True)  # position record exists but no ATR stop state
    stub._act(False, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[], stop=95.0, target=105.0)
    stub2._act(False, _bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    stub._act(True, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._act(True, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_no_pyramiding_while_long_or_pending():
    stub, calls, _ = _stub(long=True, stop=90.0, target=110.0)
    stub._act(True, _bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _stub(pending=True)
    stub2._act(True, _bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HpVwapContourLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HpVwapContourLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HpVwapContourLong(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venue = preset["backtest"]["venues"]["BINANCE"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for other in variant["venues"].values():
            assert other.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
