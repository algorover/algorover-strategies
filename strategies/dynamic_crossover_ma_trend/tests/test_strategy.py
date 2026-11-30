import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_crossover_ma_trend import (
    DynamicCrossoverMaTrend,
    DynamicCrossoverMaTrendConfig,
)
from strategies.dynamic_crossover_ma_trend.strategy import _TradeRisk


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicCrossoverMaTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_length=10,
            slow_length=25,
            ema_length=250,
            risk_amount=7.0,
            leverage=100,
            warmup_days=26,
        )
        strategy = DynamicCrossoverMaTrend(config)
        self.assertEqual(strategy.config.leverage, 100)

    def test_signal_direction_and_ema_filter(self):
        long_signal = DynamicCrossoverMaTrend._signals(
            prev_fast=99.0,
            prev_slow=100.0,
            fast=101.0,
            slow=100.0,
            close=110.0,
            ema=105.0,
        )
        short_signal = DynamicCrossoverMaTrend._signals(
            prev_fast=101.0,
            prev_slow=100.0,
            fast=99.0,
            slow=100.0,
            close=90.0,
            ema=95.0,
        )
        filtered = DynamicCrossoverMaTrend._signals(
            prev_fast=99.0,
            prev_slow=100.0,
            fast=101.0,
            slow=100.0,
            close=100.0,
            ema=105.0,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))
        self.assertEqual(filtered, (False, False))

    def test_fixed_and_trailing_risk_exits(self):
        fixed = _TradeRisk(OrderSide.BUY, 100.0, 93.0, 121.0, 7.0, 100.0)
        trailing = _TradeRisk(OrderSide.BUY, 100.0, 93.0, 121.0, 7.0, 100.0)
        self.assertTrue(DynamicCrossoverMaTrend._risk_exit(fixed, high=101.0, low=92.0))
        self.assertFalse(DynamicCrossoverMaTrend._risk_exit(trailing, high=122.0, low=116.0))
        self.assertTrue(trailing.trail_active)
        self.assertTrue(DynamicCrossoverMaTrend._risk_exit(trailing, high=124.0, low=116.5))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DynamicCrossoverMaTrendConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_length=values["fast_length"],
            slow_length=values["slow_length"],
            ema_length=values["ema_length"],
            risk_amount=values["risk_amount"],
            leverage=values["leverage"],
            warmup_days=values["warmup_days"],
        )
        DynamicCrossoverMaTrend(config)
        self.assertEqual(values["instrument_id"], payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(values["bar_type"], payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreaterEqual(values["warmup_days"] * 12, values["ema_length"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("dynamic_crossover_ma_trend", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DynamicCrossoverMaTrend)
        self.assertIs(descriptor.config_cls, DynamicCrossoverMaTrendConfig)





# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_crossover_ma_trend import strategy as _module
from strategies.dynamic_crossover_ma_trend.strategy import DynamicCrossoverMaTrend as _Strategy
from strategies.dynamic_crossover_ma_trend.strategy import DynamicCrossoverMaTrendConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-crossover-ma-trend"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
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


@_pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 126.0}, {"fast_length": 25}])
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
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == _pytest.approx(9500.0)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["risk_amount"]["constraints"]["minimum"] > 0


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _ma_stub(signals=(False, False), ema=100.0, risk="default", **kwargs):
    stub, calls, state = _order_stub(**kwargs)
    stub._advance = lambda bar, trade: (*signals, ema)
    side = _Side.BUY if kwargs.get("long") else _Side.SELL
    stub._risk = (_module._TradeRisk(side, 100.0, 95.0 if side == _Side.BUY else 105.0,
                                     120.0 if side == _Side.BUY else 80.0, 1.0, 100.0)
                  if risk == "default" else risk)
    for name in ("_should_exit",):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._risk_exit = _Strategy._risk_exit
    return stub, calls, state


def test_v3_ema_touch_closes_reduce_only_and_latches():
    stub, calls, _ = _ma_stub(long=True, ema=99.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._risk is None


def test_v3_fixed_stop_closes_short_and_missing_risk_fails_closed():
    stub, calls, _ = _ma_stub(short=True, ema=110.0)
    _Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _ma_stub(long=True, ema=90.0, risk=None)
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls2


def test_v3_entries_only_when_flat_without_pending():
    stub, calls, _ = _ma_stub(signals=(True, False), long=True, ema=90.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub2, calls2, _ = _ma_stub(signals=(True, False), pending=True, risk=None)
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _ma_stub(signals=(False, True), risk=None)
    _Strategy.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls3 == [("enter", _Side.SELL, 100.0)]


def test_v3_enter_derives_stop_from_managed_quantity():
    stub, calls, _ = _ma_stub(risk=None)
    submitted = []
    stub.instrument = _NS(price_increment=_px(0.001))
    stub.order_factory = _NS(market=lambda **kw: kw)
    stub.submit_order = submitted.append
    stub._qty = lambda price: None
    assert _Strategy._enter(stub, _Side.BUY, 100.0) is False and submitted == [] and stub._risk is None
    stub._qty = lambda price: 70.0
    assert _Strategy._enter(stub, _Side.BUY, 100.0) is True
    assert submitted[0]["quantity"] == 70.0
    assert stub._risk.stop_price == _pytest.approx(100.0 - 7.0 / 70.0)
