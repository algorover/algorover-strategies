import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from strategies.dynamic_volatility_trading_system import (
    DynamicVolatilityTradingSystem,
    DynamicVolatilityTradingSystemConfig,
)
from strategies.dynamic_volatility_trading_system import strategy as strategy_module
from strategies.dynamic_volatility_trading_system.strategy import _entry_signals

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.00:.2f}"),
        low=Price.from_str(f"{close - 1.00:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=index,
        ts_init=index,
    )


class DynamicVolatilityTradingSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str(
            "ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
        )

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = DynamicVolatilityTradingSystemConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=10000.0,
        )
        self.assertEqual(config.ema_length, 50)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_take_profit_multiplier, 3.0)
        self.assertEqual(config.macd_fast_length, 12)
        self.assertEqual(config.macd_slow_length, 26)
        self.assertEqual(config.macd_signal_length, 9)
        self.assertEqual(config.supertrend_atr_length, 10)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.trailing_stop_atr_multiplier, 2.0)
        self.assertEqual(config.extreme_move_pct, 2.0)
        self.assertEqual(config.order_fraction, 0.10)

    def test_signal_direction_matches_source(self) -> None:
        self.assertEqual(
            _entry_signals(
                close=105.0,
                ema=100.0,
                macd_crossed_above=True,
                macd_crossed_below=False,
                supertrend=102.0,
                rsi=60.0,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
            ),
            (True, False),
        )
        self.assertEqual(
            _entry_signals(
                close=95.0,
                ema=100.0,
                macd_crossed_above=False,
                macd_crossed_below=True,
                supertrend=98.0,
                rsi=40.0,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
            ),
            (False, True),
        )

    def test_numeric_indicator_path_warms_up(self) -> None:
        config = DynamicVolatilityTradingSystemConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=10000.0,
        )
        strategy = DynamicVolatilityTradingSystem(config)
        result = None
        for index in range(80):
            close = 100.0 + index * 0.5 + (0.25 if index % 3 == 0 else 0.0)
            result = strategy._advance(_bar(self.bar_type, close, index))
        self.assertIsNotNone(result)

    def test_extreme_move_exits_only_the_exposed_direction(self) -> None:
        config = DynamicVolatilityTradingSystemConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=10000.0,
        )
        strategy = DynamicVolatilityTradingSystem(config)
        strategy._advance(_bar(self.bar_type, 100.0, 1))
        strategy._advance(_bar(self.bar_type, 97.0, 2))
        self.assertTrue(
            strategy._position_exit_required(
                is_long=True,
                high=98.0,
                low=96.0,
                close=97.0,
            ),
        )
        self.assertFalse(
            strategy._position_exit_required(
                is_long=False,
                high=98.0,
                low=96.0,
                close=97.0,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_values.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_values.pop("bar_type"))
        config = DynamicVolatilityTradingSystemConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_values,
        )
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            str(instrument_id),
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_volatility_trading_system",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicVolatilityTradingSystem)
        self.assertIs(descriptor.config_cls, DynamicVolatilityTradingSystemConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = DynamicVolatilityTradingSystem._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(10000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-volatility-trading-system"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              exit_state=True):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, extreme_move_pct=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _latest_move_pct=None,
        _take_profit=200.0 if long else 1.0, _trailing_distance=5.0 if exit_state else None,
        _trailing_extreme=100.0,
        _advance=lambda bar: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    if not exit_state:
        stub._take_profit = None
    for name in ("_latch_exit", "_is_flat", "_position_exit_required", "_clear_exit_state"):
        setattr(stub, name, MethodType(getattr(DynamicVolatilityTradingSystem, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["pending"] = True
    state["positions"] = []
    DynamicVolatilityTradingSystem.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False))
    DynamicVolatilityTradingSystem.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    DynamicVolatilityTradingSystem.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]  # still exposed
    stub3, calls3, state3 = _bar_stub(short=True, signals=(True, False))
    DynamicVolatilityTradingSystem.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    state3["positions"] = []
    DynamicVolatilityTradingSystem.on_position_closed(stub3, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls3[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub3._deferred_entry is None


def test_trailing_stop_cancels_and_latches_reduce_only_close():
    stub, calls, state = _bar_stub(long=True, signals=(False, True))
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    # Still pending after flat: latch holds, no entry.
    state["positions"] = []
    state["pending"] = True
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_position_without_exit_state_is_closed():
    stub, calls, _ = _bar_stub(long=True, exit_state=False)
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_no_exit_inside_trailing_band():
    stub, calls, _ = _bar_stub(long=True)
    DynamicVolatilityTradingSystem.on_bar(stub, _market_bar(101.0, 95.1, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicVolatilityTradingSystemConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {"trailing_stop_atr_multiplier": 0.05},
    {"extreme_move_pct": 0.05},
    {"macd_fast_length": 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicVolatilityTradingSystem(_config(**overrides))


def test_preset_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicVolatilityTradingSystem(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["trailing_stop_atr_multiplier"]["constraints"]["minimum"] > 0
    assert {c["kind"] for c in manifest["risk_controls"]} >= {"position_control", "risk_exit"}


if __name__ == "__main__":
    unittest.main()
