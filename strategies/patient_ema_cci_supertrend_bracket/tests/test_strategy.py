import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.patient_ema_cci_supertrend_bracket import (
    PatientEmaCciSupertrendBracket,
    PatientEmaCciSupertrendBracketConfig,
)


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 50:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = PatientEmaCciSupertrendBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = PatientEmaCciSupertrendBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.short_ema_period, 21)
        self.assertEqual(self.config.take_profit_pct, 0.04)

    def test_advance_numeric_path(self) -> None:
        price = 50000.0
        for index in range(120):
            close = price + (index % 5) * 10.0
            open_ = close - 20.0
            self.strategy._advance(_bar(self.bar_type, open_, close, index), trade=False)
        result = self.strategy._advance(_bar(self.bar_type, price, price + 5.0, 120), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("long", result)
        self.assertIn("short", result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.patient_ema_cci_supertrend_bracket import strategy as _module
from strategies.patient_ema_cci_supertrend_bracket.strategy import PatientEmaCciSupertrendBracket as _Strategy
from strategies.patient_ema_cci_supertrend_bracket.strategy import PatientEmaCciSupertrendBracketConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "patient-ema-cci-supertrend-bracket"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'supertrend_multiplier': 0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["supertrend_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- brackets, latch and restart ----------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _bstub(*, long=False, short=False, record=True, pending=False, entered=True):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=100.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), entered)[1]
    for name in ("_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "_arm_brackets", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _bbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def _brun(stub, direction, bar=None):
    stub._advance = lambda b, trade: {"long": direction == 1, "short": direction == -1,
                                      "long_stop": 95.0, "short_stop": 105.0}
    stub.on_bar(bar or _bbar())


def test_flat_signal_enters_and_arms_brackets():
    stub, calls, _ = _bstub()
    _brun(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == 95.0 and stub._take_profit_price == pytest.approx(104.0)


def test_rejected_sizing_does_not_arm_brackets():
    stub, calls, _ = _bstub(entered=False)
    _brun(stub, -1)
    assert calls == [("enter", _Side.SELL)] and stub._stop_price == 0.0


def test_pending_order_blocks_entry():
    stub, calls, _ = _bstub(pending=True)
    _brun(stub, 1)
    assert calls == []


def test_opposite_signal_while_in_position_does_not_open():
    stub, calls, _ = _bstub(short=True)
    stub._arm_brackets(100.0, long=False, stop=105.0)
    _brun(stub, 1)
    assert calls == []


def test_stop_bracket_latches_reduce_only_close():
    stub, calls, state = _bstub(long=True)
    stub._arm_brackets(100.0, long=True, stop=95.0)
    _brun(stub, 0, _bbar(low=95.01))
    assert calls == []
    _brun(stub, 1, _bbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _brun(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _brun(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_and_take_profit():
    stub, calls, _ = _bstub(short=True)
    stub._arm_brackets(100.0, long=False, stop=105.0)
    _brun(stub, 0, _bbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _bstub(short=True)
    stub._arm_brackets(100.0, long=False, stop=105.0)
    _brun(stub, 0, _bbar(low=96.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_bracket_state_is_closed():
    stub, calls, _ = _bstub(long=True)
    _brun(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _bstub(long=True, record=False)
    stub._arm_brackets(100.0, long=True, stop=95.0)
    _brun(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
