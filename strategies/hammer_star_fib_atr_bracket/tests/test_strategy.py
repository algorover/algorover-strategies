import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hammer_star_fib_atr_bracket import (
    HammerStarFibAtrBracket,
    HammerStarFibAtrBracketConfig,
)


def _bar(close: float, ts: int, *, high: float | None = None, low: float | None = None) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    hi = close + 5.0 if high is None else high
    lo = close - 5.0 if low is None else low
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HammerStarFibAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = HammerStarFibAtrBracket(config)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertAlmostEqual(strategy.config.fib_level, 0.333)

    def test_advance_synthetic_bars(self) -> None:
        config = HammerStarFibAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = HammerStarFibAtrBracket(config)
        for i in range(25):
            strategy._advance(_bar(100.0 + i, i + 1))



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

from strategies.hammer_star_fib_atr_bracket import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.HammerStarFibAtrBracket
_CFG = _module.HammerStarFibAtrBracketConfig
_INSTRUMENT = "BTCUSDT-PERP.BINANCE"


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
    assert event["strategy_slug"] == "hammer-star-fib-atr-bracket"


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
    submits = [n for n in _ast.walk(tree) if isinstance(n, _ast.Attribute) and n.attr == "submit_order"]
    assert len(submits) == 1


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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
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


_BAR_TYPE = _BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _state(long=False, short=False):
    return {"long": long, "short": short, "high": 101.0, "low": 99.0, "close": 100.0,
            "long_stop": 95.0, "short_stop": 105.0, "long_target": 105.0, "short_target": 95.0}


def _market_bar(high, low):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low))


def _stub(*, long=False, short=False, pending=False, state=None, stop=0.0, target=0.0, submitted=True):
    calls = []
    st = {"long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR_TYPE, instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"]),
        _exit_pending=False, _stop_price=stop, _take_profit_price=target,
        _advance=lambda bar: state,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or submitted,
    )
    for name in ("_latch_exit", "_arm_bracket", "_clear_bracket"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, st


def test_v3_entry_arms_bracket_only_when_submitted():
    stub, calls, _ = _stub(state=_state(long=True))
    _CLS.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (95.0, 105.0)
    stub2, _, _ = _stub(state=_state(short=True), submitted=False)
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0))
    assert (stub2._stop_price, stub2._take_profit_price) == (0.0, 0.0)


def test_v3_long_stop_latches_until_flat_without_pending():
    stub, calls, st = _stub(long=True, stop=95.0, target=105.0, state=_state(long=True))
    _CLS.on_bar(stub, _market_bar(104.9, 95.1))
    assert calls == []
    _CLS.on_bar(stub, _market_bar(104.9, 95.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0
    st["long"] = False
    st["pending"] = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_short_stop_and_target():
    stub, calls, _ = _stub(short=True, stop=105.0, target=95.0)
    _CLS.on_bar(stub, _market_bar(105.0, 99.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(short=True, stop=105.0, target=95.0)
    _CLS.on_bar(stub2, _market_bar(101.0, 95.0))
    assert ("close", _INSTRUMENT, True) in calls2


def test_v3_restart_position_without_bracket_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, state=_state(long=True))
    _CLS.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_no_entry_while_in_position_or_pending():
    stub, calls, _ = _stub(long=True, stop=90.0, target=110.0, state=_state(short=True))
    _CLS.on_bar(stub, _market_bar(101.0, 99.0))
    stub2, calls2, _ = _stub(pending=True, state=_state(long=True))
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0))
    assert calls == [] and calls2 == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_atr_mult": 0.05},
    {"atr_min_mult": -1.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
