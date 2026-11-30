"""Salmon package tests (Strategy Refactor V3)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.salmon import strategy as module
from strategies.salmon.strategy import Salmon, SalmonConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
HOUR = 3_600_000_000_000


def _preset(name: str = "default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())


def _config(name: str = "default", **overrides):
    cfg = {**_preset(name)["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return SalmonConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return NS(
        config=NS(**cfg), portfolio=object(), cache=object(),
        instrument=NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                      make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Salmon._position_quantity(stub, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "salmon"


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
    submits = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "submit_order"]
    assert len(submits) == 1


@pytest.mark.parametrize("name", ["default", "research"])
def test_preset_loads_and_matches_venue_and_manifest(name):
    preset = _preset(name)
    assert preset["strategy"] == _preset()["strategy"]
    strategy = Salmon(_config(name))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue["default_leverage"] == strategy.config.leverage
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping: balance x base_margin_pct 2 x base_leverage 1.2.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.024)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime" and definitions[field]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_roe_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.05}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_roe_pct': 0.05}, {'stop_loss_roe_pct': 120.0}, {'apex_roe_leverage': 0.5}, {'apex_size_multiplier': 5.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Salmon(_config(**overrides))


def test_apex_tier_fits_envelope_and_scales_target(capsys):
    cfg = _preset()["strategy"]
    top = _size(_sizing_stub(), strategy_size_multiplier=cfg["apex_size_multiplier"])
    event = _event(capsys)
    # Source apex tier: 6% margin x 1.5 leverage = 0.09 of equity.
    expected = cfg["initial_capital"] * 0.09 / (100.0 * 2.0)
    assert float(top) == pytest.approx(expected, abs=0.01)
    assert event["context"]["strategy_size_multiplier"] == 3.75
    assert cfg["order_fraction"] * cfg["good_size_multiplier"] == pytest.approx(0.048)
    # Apex tier on top of an existing base-size position is rejected.
    assert _size(_sizing_stub(), gross=cfg["initial_capital"] * _sizing_stub().config.max_equivalent_leverage,
                 strategy_size_multiplier=cfg["apex_size_multiplier"]) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_score_tiers_map_to_multiplier_and_roe_leverage():
    stub = NS(config=NS(**_preset()["strategy"]))
    assert Salmon._sizing(stub, 8.0) == (3.75, 1.5)
    assert Salmon._sizing(stub, 6.0) == (2.0, 1.2)
    assert Salmon._sizing(stub, 4.0) == (1.0, 1.2)


def test_detect_reversion_signal_long_cross_back():
    closes = [100.0] * 10 + [100.0 - 2 * i for i in range(1, 15)] + [73.0, 76.0, 80.0, 85.0, 90.0]
    signal = module._detect_reversion_signal(closes, period=18, oversold=30.0, overbought=70.0,
                                             cross_lookback=5)
    assert signal["direction"] == "LONG" and signal["score"] == 7.0
    assert module._detect_reversion_signal(closes[:-3], period=18, oversold=30.0,
                                           overbought=70.0, cross_lookback=5) is None


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None, roe=1.2):
    calls = []
    state = {"flat": flat, "pending": pending, "signal": None,
             "positions": [] if flat else [NS(avg_px_open=avg_px_open)]}
    cfg = NS(**{**_preset()["strategy"], "instrument_id": INSTRUMENT})
    stub = NS(
        id="S-1", config=cfg, instrument=object(), log=NS(info=lambda m: None),
        portfolio=NS(is_flat=lambda i: state["flat"]),
        cache=NS(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _closes=[100.0] * 40, _append_close=lambda c: None, _is_signal_bar=lambda bar: True,
        _last_signal_ns=None, _entry_ns=None if entry_side is None else 1,
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=roe, _peak_roe_pct=0.0, _exit_pending=False,
        _enter=lambda side, price, mult, roe_lev, ts: calls.append(("enter", side, price, mult, roe_lev)) or True,
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_recently_signaled", "_sizing"):
        setattr(stub, name, MethodType(getattr(Salmon, name), stub))
    return stub, calls, state


def _bar(close, ts=HOUR):
    return NS(close=NS(as_double=lambda: close), ts_event=ts)


def _run(stub, state, bar):
    with patch.object(module, "_detect_reversion_signal", return_value=state["signal"]):
        Salmon.on_bar(stub, bar)


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): ROE stop -8 with ROE leverage 1.2 -> price 93.33.
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    _run(stub, state, _bar(93.34))
    assert calls == []
    _run(stub, state, _bar(93.33, 2 * HOUR))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_short_roe_stop():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.SELL)
    _run(stub, state, _bar(106.66))
    assert calls == []
    _run(stub, state, _bar(106.67))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_trailing_lock_closes_after_peak():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    _run(stub, state, _bar(110.0))  # ROE +12 -> lock 40% of peak
    assert calls == []
    _run(stub, state, _bar(103.99))  # ROE +4.79 <= 4.8 floor
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_opposite_signal_closes_without_reversal():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    state["signal"] = {"direction": "SHORT", "score": 8.0}
    _run(stub, state, _bar(100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(flat=False)
    state["signal"] = {"direction": "LONG", "score": 8.0}
    stub._exit_pending = True
    _run(stub, state, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    _run(stub, state, _bar(100.0, 2 * HOUR))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, state, _bar(100.0, 3 * HOUR))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 3.75, 1.5)


def test_restart_open_position_without_entry_state_is_closed_not_added():
    stub, calls, state = _stub(flat=False, entry_side=None)
    state["signal"] = {"direction": "LONG", "score": 8.0}
    _run(stub, state, _bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_open_position_never_adds_on_signal():
    stub, calls, state = _stub(flat=False, entry_side=OrderSide.BUY)
    state["signal"] = {"direction": "LONG", "score": 8.0}
    _run(stub, state, _bar(100.0))
    assert calls == []


def test_pending_order_blocks_entry_and_short_needs_allow_short():
    stub, calls, state = _stub(flat=True, pending=True)
    state["signal"] = {"direction": "LONG", "score": 8.0}
    _run(stub, state, _bar(100.0))
    stub2, calls2, state2 = _stub(flat=True)
    state2["signal"] = {"direction": "SHORT", "score": 8.0}
    _run(stub2, state2, _bar(100.0))
    stub3, calls3, state3 = _stub(flat=True)
    state3["signal"] = {"direction": "LONG", "score": 5.5}
    _run(stub3, state3, _bar(100.0))
    assert calls == [] and calls2 == [] and calls3 == []
