import unittest
from algorover_backtest_core.order_sizing import capital_fraction_decision, validate_order_minimums
from strategies.laguerre_rsi_trend.strategy import laguerre_direction

class LaguerreDirectionTests(unittest.TestCase):
    def test_requires_midline_cross_and_ema_agreement(self) -> None:
        self.assertEqual(laguerre_direction(previous=0.4,current=0.6,close=101,ema=100),"LONG")
        self.assertEqual(laguerre_direction(previous=0.6,current=0.4,close=99,ema=100),"SHORT")
        self.assertIsNone(laguerre_direction(previous=0.4,current=0.6,close=99,ema=100))

    def test_managed_sizing_amplifies_notional_with_leverage(self) -> None:
        decision = capital_fraction_decision(
            initial_capital=10_000,
            leverage=3,
            order_fraction=0.8,
            max_total_exposure_fraction=1,
            price=2_000,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )

        self.assertEqual(decision.sizing_capital, 30_000)
        self.assertEqual(decision.target_notional, 24_000)
        self.assertEqual(decision.raw_quantity, 12)

    def test_okx_contract_quantity_uses_contract_value_multiplier(self) -> None:
        decision = capital_fraction_decision(
            initial_capital=1_000,
            leverage=1,
            order_fraction=0.8,
            max_total_exposure_fraction=1,
            price=100_000,
            contract_multiplier=0.01,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        minimums = validate_order_minimums(
            quantity=0.14,
            price=100_000,
            contract_multiplier=0.01,
            min_quantity=0.01,
        )

        self.assertEqual(decision.target_notional, 800)
        self.assertEqual(decision.raw_quantity, 0.8)
        self.assertAlmostEqual(minimums.actual_notional, 140)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.laguerre_rsi_trend import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.LaguerreRsiTrend
_CFG = _module.LaguerreRsiTrendConfig
_SLUG = "laguerre-rsi-trend"
_LEGACY_NOTIONAL = 0.8
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_BAR_TYPE = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: close))


def _trend_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
                stop=0.0, atr=2.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        atr=_NS(initialized=True, value=atr), stop_price=stop, hold_bars=0, _exit_pending=False,
        _pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_restore_stop", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entry_only_from_flat_and_opposite_cross_only_closes():
    stub, calls, _ = _trend_stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG")
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub2, calls2, _ = _trend_stub(long=True, stop=90.0)
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), "SHORT")
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert not [c for c in calls2 if c[0] == "enter"] and stub2._exit_pending is True


def test_v3_atr_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _trend_stub(short=True, stop=104.0)
    _CLS._trade(stub, _market_bar(103.9, 99.0, 100.0), None)
    assert calls == []
    _CLS._trade(stub, _market_bar(104.0, 99.0, 100.0), None)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG")
    assert calls[-1] == ("close", _INSTRUMENT, True)


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    mult = _preset()["strategy"]["atr_stop_multiple"]
    stub, calls, _ = _trend_stub(long=True, avg_px_open=200.0, atr=2.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 - 2.0 * mult + 0.01, 199.0), None)
    assert calls == [] and stub.stop_price == _pytest.approx(200.0 - 2.0 * mult)
    _CLS._trade(stub, _market_bar(201.0, 200.0 - 2.0 * mult, 199.0), None)
    assert ("close", _INSTRUMENT, True) in calls
    stub2, calls2, _ = _trend_stub(long=True, open_positions=[])
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), None)
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _trend_stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG")
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"atr_stop_multiple": 0.05},
    {"atr_stop_multiple": 25.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
