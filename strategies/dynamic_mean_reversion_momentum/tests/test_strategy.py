import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dynamic_mean_reversion_momentum import (
    DynamicMeanReversionMomentumConfig,
    DynamicMeanReversionMomentumStrategy,
)
from strategies.dynamic_mean_reversion_momentum.strategy import _entry_signal


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    base_timestamp = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    timestamp = base_timestamp + index * 7_200_000_000_000
    close_price = Price.from_str(f"{close:.4f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=close_price,
        high=Price.from_str(f"{(high if high is not None else close):.4f}"),
        low=Price.from_str(f"{(low if low is not None else close):.4f}"),
        close=close_price,
        volume=Quantity.from_str("10.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicMeanReversionMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            bb_length=20,
            bb_mult=2.0,
            atr_length=14,
            atr_multiple=2.0,
        )
        strategy = DynamicMeanReversionMomentumStrategy(config)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.atr_multiple, 2.0)

    def test_strict_signal_direction(self):
        self.assertEqual(_entry_signal(89.0, 90.0, 110.0, 29.0, 30.0, 70.0), OrderSide.BUY)
        self.assertEqual(_entry_signal(111.0, 90.0, 110.0, 71.0, 30.0, 70.0), OrderSide.SELL)
        self.assertIsNone(_entry_signal(90.0, 90.0, 110.0, 29.0, 30.0, 70.0))
        self.assertIsNone(_entry_signal(89.0, 90.0, 110.0, 30.0, 30.0, 70.0))

    def test_indicator_warmup_and_dynamic_brackets(self):
        config = DynamicMeanReversionMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DynamicMeanReversionMomentumStrategy(config)
        snapshot = None
        for index in range(1, 21):
            snapshot = strategy._advance(_make_bar(100.0 + index, index=index))
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        close, _, _, rsi, atr = snapshot
        self.assertEqual(rsi, 100.0)
        strategy._side = OrderSide.BUY
        strategy._refresh_brackets(close, atr)
        self.assertAlmostEqual(strategy._stop_price, close - 2.0 * atr)
        self.assertAlmostEqual(strategy._take_profit_price, close + 2.0 * atr)

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DynamicMeanReversionMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_mean_reversion_momentum import strategy as _module

_Strategy = DynamicMeanReversionMomentumStrategy
_Config = DynamicMeanReversionMomentumConfig
_SLUG = "dynamic-mean-reversion-momentum"


def _preset() -> dict:
    return json.loads((PACKAGE_DIR / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE_DIR / "marketplace.json").read_text())


def test_local_discovery_resolves_package():
    descriptor = resolve_strategy(
        "dynamic_mean_reversion_momentum", strategies_root=Path(__file__).resolve().parents[2],
    )
    assert descriptor.strategy_cls is _Strategy and descriptor.config_cls is _Config


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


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
    tree = _ast.parse((PACKAGE_DIR / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"atr_multiple": 0.05},
    {"rsi_oversold": 80.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.leverage * cfg.order_fraction == _pytest.approx(0.1)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["atr_multiple"]["constraints"]["minimum"] > 0
    assert profile["shorting_required"] is True


_INSTRUMENT = _preset()["strategy"]["instrument_id"]
_BT = BarType.from_str(_preset()["strategy"]["bar_type"])


def _px(value):
    return _NS(as_double=lambda: value)


def _bar(high, low, close):
    return _NS(bar_type=_BT, high=_px(high), low=_px(low), close=_px(close))


def _stub(snapshot, *, long=False, short=False, pending=False, records=True):
    calls = []
    state = {"positions": [_NS(avg_px_open=100.0)] if (long or short) and records else [],
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BT,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BT}),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _side=None,
        _take_profit_price=0.0, _stop_price=0.0,
        _advance=lambda bar: snapshot,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, close, atr: calls.append(("enter", side, close, atr)),
    )
    for name in ("_latch_exit", "_is_flat", "_has_position_record", "_reset_bracket",
                 "_refresh_brackets", "_bracket_hit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_NEUTRAL = (100.0, 90.0, 110.0, 50.0, 1.0)
_LONG_SIGNAL = (89.0, 90.0, 110.0, 20.0, 1.0)
_SHORT_SIGNAL = (111.0, 90.0, 110.0, 80.0, 1.0)


def test_v3_atr_stop_touch_latches_until_flat_without_entry():
    stub, calls, state = _stub(_LONG_SIGNAL, long=True)
    stub._side, stub._stop_price, stub._take_profit_price = OrderSide.BUY, 95.0, 105.0
    _Strategy.on_bar(stub, _bar(100.0, 95.0, 96.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._side is None
    flat, flat_calls, flat_state = _stub(_LONG_SIGNAL, pending=True)
    flat._exit_pending = True
    _Strategy.on_bar(flat, _bar(100.0, 95.0, 96.0))
    assert not [c for c in flat_calls if c[0] == "enter"] and flat._exit_pending is True
    flat_state["pending"] = False
    _Strategy.on_bar(flat, _bar(100.0, 95.0, 89.0))
    assert flat._exit_pending is False and flat_calls[-1][0] == "enter"


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(_NEUTRAL, short=True, records=False)
    _Strategy.on_bar(stub, _bar(100.0, 100.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(_SHORT_SIGNAL, long=True)
    stub._side, stub._stop_price, stub._take_profit_price = OrderSide.BUY, 50.0, 150.0
    _Strategy.on_bar(stub, _bar(112.0, 108.0, 111.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 111.0, 1.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 111.0, 1.0) and stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(_SHORT_SIGNAL, long=True)
    stub._side, stub._stop_price, stub._take_profit_price = OrderSide.BUY, 50.0, 150.0
    _Strategy.on_bar(stub, _bar(112.0, 108.0, 111.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(_SHORT_SIGNAL, long=True)
    stub2._side, stub2._stop_price, stub2._take_profit_price = OrderSide.BUY, 50.0, 150.0
    _Strategy.on_bar(stub2, _bar(112.0, 108.0, 111.0))
    state2["positions"], state2["pending"] = [], True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_and_pending_blocks():
    stub, calls, _ = _stub(_LONG_SIGNAL)
    _Strategy.on_bar(stub, _bar(90.0, 88.0, 89.0))
    assert calls == [("enter", OrderSide.BUY, 89.0, 1.0)]
    pending, pending_calls, _ = _stub(_LONG_SIGNAL, pending=True)
    _Strategy.on_bar(pending, _bar(90.0, 88.0, 89.0))
    assert pending_calls == []


if __name__ == "__main__":
    unittest.main()
