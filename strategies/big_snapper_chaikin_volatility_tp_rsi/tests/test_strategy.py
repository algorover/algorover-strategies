from __future__ import annotations

import inspect
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

import strategies.big_snapper_chaikin_volatility_tp_rsi as strategy_package
from strategies.big_snapper_chaikin_volatility_tp_rsi.strategy import BigSnapperSignal
from strategies.big_snapper_chaikin_volatility_tp_rsi.strategy import PineEma
from strategies.big_snapper_chaikin_volatility_tp_rsi.strategy import PineRsi
from strategies.big_snapper_chaikin_volatility_tp_rsi.strategy import hull_moving_average


def new_signal() -> BigSnapperSignal:
    """Return a compact source-default signal suitable for focused state tests."""
    return BigSnapperSignal(
        coloured_length=4,
        medium_length=2,
        supertrend_factor=3.618,
        supertrend_length=2,
        rsi_length=2,
        overbought=70.0,
        oversold=30.0,
        long_take_profit_rsi=63.8,
        short_take_profit_rsi=36.2,
        chaikin_ema_length=2,
        chaikin_roc_length=2,
        chaikin_trigger=0.0,
        entry_volatility_threshold=3.5,
        stop_range_factor=0.7,
    )


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_sma_seed_then_recursive_updates(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_hma_uses_rounded_square_root_length(self) -> None:
        self.assertIsNone(hull_moving_average([1.0] * 11, 10))
        self.assertEqual(hull_moving_average([1.0] * 12, 10), 1.0)

    def test_rsi_arms_at_source_threshold_extremes(self) -> None:
        rsi = PineRsi(2)
        self.assertIsNone(rsi.update(1.0))
        self.assertIsNone(rsi.update(2.0))
        self.assertEqual(rsi.update(3.0), 100.0)


class SignalLifecycleTest(unittest.TestCase):
    def test_long_stop_uses_signal_bar_range_and_strict_low_cross(self) -> None:
        signal = new_signal()
        signal.up = True
        signal.long_entry = 100.0
        signal.long_stop = 93.0
        equal = signal.update(open_price=95.0, high=101.0, low=93.0, close=96.0)
        self.assertFalse(equal.close_long)
        crossed = signal.update(open_price=95.0, high=101.0, low=92.9, close=96.0)
        self.assertTrue(crossed.close_long)
        self.assertEqual(crossed.desired_side, None)

    def test_historical_warmup_updates_indicators_without_trading_state(self) -> None:
        signal = new_signal()
        signal.long_buffer = True
        signal.trigger_long = True
        signal.range_ema_values.extend([1.0, 1.0])
        decision = signal.update(
            open_price=100.0,
            high=110.0,
            low=90.0,
            close=105.0,
            trading_enabled=False,
        )
        self.assertEqual(decision.desired_side, None)
        self.assertFalse(signal.up)

    def test_source_does_not_apply_a_short_stop(self) -> None:
        signal = new_signal()
        signal.down = True
        signal.short_entry = 100.0
        decision = signal.update(open_price=104.0, high=120.0, low=99.0, close=103.0)
        self.assertFalse(decision.close_short)
        self.assertEqual(decision.desired_side, "SHORT")


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_discovery_resolves_local_package(self) -> None:
        descriptor = resolve_strategy(
            "big_snapper_chaikin_volatility_tp_rsi",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, strategy_package.BigSnapperChaikinVolatilityTpRsi)
        self.assertIs(descriptor.config_cls, strategy_package.BigSnapperChaikinVolatilityTpRsiConfig)

    def _managed_strategy(self):
        config = strategy_package.BigSnapperChaikinVolatilityTpRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.1,
            max_equivalent_leverage=1.0,
        )
        strategy = strategy_package.BigSnapperChaikinVolatilityTpRsi(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.6f}"),
        )
        return strategy

    def test_fixed_one_btc_reference_maps_to_managed_notional_and_caps(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.big_snapper_chaikin_volatility_tp_rsi.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(100000.0)
        self.assertEqual(quantity.as_double(), 1.0)
        for gross, reserved in ((100000.0, 0.0), (0.0, 100000.0)):
            output = StringIO()
            with patch(
                "strategies.big_snapper_chaikin_volatility_tp_rsi.strategy.sizing_snapshot",
                return_value=(100000.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(100000.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_reversal_closes_then_waits_until_flat(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._close_for_reversal("LONG")
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, "LONG")

        not_flat = SimpleNamespace(is_flat=lambda _instrument: False)
        with (
            patch.object(strategy_package.BigSnapperChaikinVolatilityTpRsi, "portfolio", new_callable=PropertyMock, return_value=not_flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(100000.0))
        enter.assert_not_called()

        flat = SimpleNamespace(is_flat=lambda _instrument: True)
        with (
            patch.object(strategy_package.BigSnapperChaikinVolatilityTpRsi, "portfolio", new_callable=PropertyMock, return_value=flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertTrue(strategy._process_pending_side(100000.0))
        enter.assert_called_once_with("LONG", 100000.0)
        self.assertIsNone(strategy._pending_side)


if __name__ == "__main__":
    unittest.main()
