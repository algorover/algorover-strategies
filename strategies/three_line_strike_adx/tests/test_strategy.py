from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.three_line_strike_adx as package
from strategies.three_line_strike_adx.strategy import Candle
from strategies.three_line_strike_adx.strategy import SourceAdx
from strategies.three_line_strike_adx.strategy import ThreeLineStrikeAdx
from strategies.three_line_strike_adx.strategy import ThreeLineStrikeAdxConfig
from strategies.three_line_strike_adx.strategy import exit_prices
from strategies.three_line_strike_adx.strategy import three_line_strike_signal


class ThreeLineStrikeAdxTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = ThreeLineStrikeAdxConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ThreeLineStrikeAdx(config)

        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.adx_period, 14)
        self.assertEqual(config.adx_threshold, 25.0)
        self.assertEqual(config.stop_loss_atr, 1.0)
        self.assertEqual(config.take_profit_atr, 2.0)
        self.assertTrue(config.enable_bullish)
        self.assertTrue(config.enable_bearish)
        self.assertEqual(repr(strategy.atr), "AverageTrueRange(14, WILDER, True, 0.0)")

    def test_bullish_pattern_requires_three_red_and_larger_green_body(self):
        candles = [
            Candle(103.0, 102.0),
            Candle(102.0, 101.0),
            Candle(101.0, 99.0),
            Candle(99.0, 102.0),
        ]

        signal = three_line_strike_signal(candles, adx=25.1, adx_threshold=25.0)
        at_threshold = three_line_strike_signal(candles, adx=25.0, adx_threshold=25.0)

        self.assertTrue(signal.bullish)
        self.assertFalse(signal.bearish)
        self.assertFalse(at_threshold.bullish)

    def test_bearish_pattern_and_direction_switches_match_source(self):
        candles = [
            Candle(99.0, 100.0),
            Candle(100.0, 101.0),
            Candle(101.0, 103.0),
            Candle(103.0, 100.0),
        ]

        signal = three_line_strike_signal(candles, adx=30.0, adx_threshold=25.0)
        disabled = three_line_strike_signal(
            candles,
            adx=30.0,
            adx_threshold=25.0,
            enable_bearish=False,
        )

        self.assertFalse(signal.bullish)
        self.assertTrue(signal.bearish)
        self.assertFalse(disabled.bearish)

    def test_exit_prices_and_full_equity_sizing_match_source(self):
        long_prices = exit_prices(
            is_long=True,
            close=100.0,
            atr=4.0,
            stop_loss_atr=1.0,
            take_profit_atr=2.0,
        )
        short_prices = exit_prices(
            is_long=False,
            close=100.0,
            atr=4.0,
            stop_loss_atr=1.0,
            take_profit_atr=2.0,
        )

        self.assertEqual(long_prices.stop_loss, 96.0)
        self.assertEqual(long_prices.take_profit, 108.0)
        self.assertEqual(short_prices.stop_loss, 104.0)
        self.assertEqual(short_prices.take_profit, 92.0)

    def test_source_adx_uses_nested_wilder_warmup(self):
        adx = SourceAdx(3)
        values = []
        for index in range(7):
            values.append(
                adx.update(
                    high=10.0 + index,
                    low=8.0 + index * 0.5,
                    close=9.0 + index * 0.75,
                )
            )

        self.assertIsNone(values[3])
        self.assertIsNotNone(values[-1])
        self.assertTrue(adx.initialized)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = ThreeLineStrikeAdxConfig(**strategy_payload)
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), strategy_payload["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy_payload["bar_type"])
        self.assertEqual(market["instrument_id"], strategy_payload["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_payload["bar_type"])
        self.assertGreater(payload["backtest"]["days"], 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [ThreeLineStrikeAdxConfig])
        self.assertEqual(strategies, [ThreeLineStrikeAdx])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_line_strike_adx import strategy as _module
from strategies.three_line_strike_adx.strategy import ThreeLineStrikeAdx as _Strategy
from strategies.three_line_strike_adx.strategy import ThreeLineStrikeAdxConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-line-strike-adx"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_atr": 0.001},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: position_size_pct 100% of equity -> order_fraction 1.0 at leverage 1 (ruling: envelope 1.0).
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(95000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_atr"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- bracket entry, reversal, restart and latch behaviour ---------------------------

from nautilus_trader.model.enums import OrderType as _OrderType

_INSTR = "X-PERP.BINANCE"
_NONE = _module.StrikeSignal(bullish=False, bearish=False)
_BULL = _module.StrikeSignal(bullish=True, bearish=False)
_BEAR = _module.StrikeSignal(bullish=False, bearish=True)


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close), open=f(close))


def _pos(long=True):
    return _NS(is_long=long, is_short=not long)


def _stub(*, position=None, stop=True, pending=False, opening=False, signal=_NONE):
    calls = []
    live = {"positions": [position] if position else [], "stop": stop, "pending": pending,
            "opening": opening, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", _bars_seen=10**6,
        config=_NS(instrument_id=_INSTR, bar_type="BT", ema_period=200),
        atr=_NS(initialized=True, value=2.0), adx=_NS(initialized=True),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _update_signal=lambda bar: live["signal"],
        _stop_order=None, _take_profit_order=None, _exit_pending=False, _deferred_entry=None,
        _has_stop_order=lambda: live["stop"],
        _has_pending_orders=lambda: live["pending"], _has_pending=lambda: live["pending"],
        _has_opening_order=lambda: live["opening"],
        _refresh_protective_orders=lambda **kw: calls.append(("refresh", kw["is_long"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_with_protection=lambda side, close, atr: calls.append(("open", side, close, atr)),
    )
    for name in ("_latch_exit", "_is_flat", "_clear_protective_orders"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_pattern_opens_bracket_through_sizing_path():
    stub, calls, _ = _stub(signal=_BULL)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("open", _Side.BUY, 100.0, 2.0)]


def test_bracket_children_are_reduce_only():
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.model.identifiers import InstrumentId, StrategyId, TraderId
    from nautilus_trader.model.objects import Price, Quantity

    factory = OrderFactory(trader_id=TraderId("T-1"), strategy_id=StrategyId("S-1"), clock=TestClock())
    orders = factory.bracket(instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), order_side=_Side.BUY,
                             quantity=Quantity.from_str("1"), sl_trigger_price=Price.from_str("90"),
                             tp_price=Price.from_str("110"), tp_post_only=False).orders
    assert not orders[0].is_reduce_only and orders[1].is_reduce_only and orders[2].is_reduce_only
    assert orders[1].order_type == _OrderType.STOP_MARKET


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(position=_pos(True), signal=_BEAR)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry == (_Side.SELL, 100.0, 2.0)
    entry = stub._deferred_entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still in position -> no entry
    assert not _opens(calls)
    live["positions"] = []
    live["opening"] = True
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _opens(calls)
    live["opening"] = False
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", _Side.SELL, 100.0, 2.0)]


def test_same_side_pattern_refreshes_protection_without_adding():
    stub, calls, _ = _stub(position=_pos(True), signal=_BULL)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("refresh", True)]


def test_restart_position_without_stop_order_is_closed_and_latched():
    stub, calls, live = _stub(position=_pos(True), stop=False, signal=_BULL)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live["positions"] = []
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(position=_pos(True))
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
