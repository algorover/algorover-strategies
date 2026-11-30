from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import rsi_macd_support_resistance as strategy_package
from strategies.rsi_macd_support_resistance.strategy import RsiMacdSupportResistanceConfig
from strategies.rsi_macd_support_resistance.strategy import _Rsi
from strategies.rsi_macd_support_resistance.strategy import signal_action


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_cross_oversold_rsi_and_support_proximity(self) -> None:
        action = signal_action(-1.0, -0.5, 0.2, 0.1, 29.0, 100.5, 100.0, 120.0, 70.0, 30.0, 0.01)
        self.assertEqual(action, "LONG")
        self.assertIsNone(
            signal_action(-1.0, -0.5, 0.2, 0.1, 30.0, 100.5, 100.0, 120.0, 70.0, 30.0, 0.01),
        )
        self.assertIsNone(
            signal_action(-1.0, -0.5, 0.2, 0.1, 29.0, 102.0, 100.0, 120.0, 70.0, 30.0, 0.01),
        )

    def test_short_requires_cross_overbought_rsi_and_resistance_proximity(self) -> None:
        action = signal_action(1.0, 0.5, -0.2, -0.1, 71.0, 99.5, 80.0, 100.0, 70.0, 30.0, 0.01)
        self.assertEqual(action, "SHORT")
        self.assertIsNone(
            signal_action(1.0, 0.5, -0.2, -0.1, 70.0, 99.5, 80.0, 100.0, 70.0, 30.0, 0.01),
        )
        self.assertIsNone(
            signal_action(1.0, 0.5, -0.2, -0.1, 71.0, 98.0, 80.0, 100.0, 70.0, 30.0, 0.01),
        )

    def test_equal_previous_values_form_cross_boundaries(self) -> None:
        self.assertEqual(
            signal_action(0.0, 0.0, 0.1, 0.0, 29.0, 100.5, 100.0, 120.0, 70.0, 30.0, 0.01),
            "LONG",
        )
        self.assertEqual(
            signal_action(0.0, 0.0, -0.1, 0.0, 71.0, 99.5, 80.0, 100.0, 70.0, 30.0, 0.01),
            "SHORT",
        )

    def test_rsi_uses_wilder_seed_and_flat_series_value(self) -> None:
        rsi = _Rsi(3)
        for close in (10.0, 11.0, 12.0, 13.0):
            rsi.update_raw(close)
        self.assertTrue(rsi.initialized)
        self.assertEqual(rsi.value, 100.0)
        rsi.reset()
        for close in (10.0, 10.0, 10.0, 10.0):
            rsi.update_raw(close)
        self.assertEqual(rsi.value, 50.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = RsiMacdSupportResistanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            rsi_length=14,
            support_resistance_length=100,
            proximity_fraction=0.01,
            stop_loss_pct=5.0,
            warmup_days=1,
        )
        self.assertEqual(
            (
                config.rsi_overbought,
                config.rsi_oversold,
                config.macd_fast_length,
                config.macd_slow_length,
                config.macd_signal_length,
            ),
            (70.0, 30.0, 12, 26, 9),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = RsiMacdSupportResistanceConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 1440, config.support_resistance_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "rsi_macd_support_resistance", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "RsiMacdSupportResistance")
        self.assertEqual(descriptor.config_cls.__name__, "RsiMacdSupportResistanceConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["RsiMacdSupportResistance", "RsiMacdSupportResistanceConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "rsi-macd-support-resistance")
        self.assertTrue(payload["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_macd_support_resistance import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiMacdSupportResistance
_CFG = _module.RsiMacdSupportResistanceConfig
_SLUG = "rsi-macd-support-resistance"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.372035
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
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
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


import collections as _collections  # noqa: E402

_module_signal = [None]


@_pytest.fixture(autouse=True)
def _patched_signal(monkeypatch):
    monkeypatch.setattr(_module, "signal_action", lambda *a: _module_signal[0])


_STOP_PCT = 5.0
_SIG = {"long": "LONG", "short": "SHORT", "none": None}


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, record=True, sig="none", **extra):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg_px_open)] if (long or short) and record else []}
    bar_type = _market_bar().bar_type
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type,
        config=_NS(**{**{k: getattr(cfg, k) for k in cfg.__struct_fields__},
                      "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        **extra,
    )
    for name in ('_risk_exit_hit', '_flip', 'on_position_closed', '_latch_exit', '_is_flat', '_has_pending', '_risk_exit', '_submit_entry', '_process_bar'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = None
    stub.macd = _NS(update_raw=lambda c: None, initialized=True, line=1.0, signal=_NS(value=0.0))
    stub.rsi = _NS(update_raw=lambda c: None, initialized=True, value=50.0)
    stub.lows = _collections.deque([90.0] * 100, maxlen=100)
    stub.highs = _collections.deque([110.0] * 100, maxlen=100)
    stub.previous_macd = 0.0
    stub.previous_signal = 0.0
    _module_signal[0] = _SIG[sig]
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def test_v3_flat_signal_enters_and_same_side_does_not_add():
    stub, calls, _ = _stub(sig="long")
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(long=True, sig="long")
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, sig="long")
    _CLS.on_bar(stub, _market_bar())
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True, sig="long")
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0)
    stub, calls, state = _stub(long=True, sig="short")
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _INSTRUMENT, True)] and stub._deferred_entry[0] == _Side.SELL


def test_v3_stop_from_actual_average_entry_latches_reduce_only_close():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, state = _stub(long=True)
    _CLS.on_bar(stub, _market_bar(low=edge + 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=edge))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)] and stub._exit_pending
    edge = 100.0 * (100.0 + _STOP_PCT) / 100.0
    stub, calls, state = _stub(short=True)
    _CLS.on_bar(stub, _market_bar(high=edge - 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(high=edge))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)] and stub._exit_pending


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(high=201.0, low=200.0 * (100.0 - _STOP_PCT) / 100.0 + 0.5, close=199.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(high=201.0, low=200.0 * (100.0 - _STOP_PCT) / 100.0, close=190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(short=True, record=False)
    _CLS.on_bar(stub2, _market_bar())
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, sig="long")
    stub._exit_pending = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_fixed_quantity_mapping_meets_venue_minimum():
    cfg = _preset()["strategy"]
    per_order = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert per_order == _pytest.approx(1860.175)
    assert per_order >= 20.0  # Binance ETHUSDT perpetual min_notional


if __name__ == "__main__":
    unittest.main()
