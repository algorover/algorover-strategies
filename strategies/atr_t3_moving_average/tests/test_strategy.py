from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_t3_moving_average as package
from strategies.atr_t3_moving_average.strategy import AtrT3MovingAverage
from strategies.atr_t3_moving_average.strategy import AtrT3MovingAverageConfig
from strategies.atr_t3_moving_average.strategy import AtrTrendState
from strategies.atr_t3_moving_average.strategy import T3State
from strategies.atr_t3_moving_average.strategy import WilderAtr
from strategies.atr_t3_moving_average.strategy import evaluate_signals


class AtrT3MovingAverageTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = AtrT3MovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )

        self.assertFalse(config.enable_shorts)
        self.assertEqual(config.channel_percent, 5.0)
        self.assertEqual(config.t3_period, 25)
        self.assertEqual(config.t3_volume_factor, 0.72)
        self.assertEqual(config.primary_atr_factor, 5)
        self.assertEqual(config.primary_atr_period, 5)
        self.assertEqual(config.fast_atr_factor, 1)
        self.assertEqual(config.fast_atr_period, 1)
        self.assertIsNotNone(AtrT3MovingAverage(config))

    def test_t3_ema_cascade_seeds_from_the_first_source_value(self):
        t3 = T3State(period=25, volume_factor=0.72)

        self.assertAlmostEqual(t3.update(100.0), 100.0)
        self.assertGreater(t3.update(110.0), 100.0)
        self.assertLess(t3.update(110.0), 110.0)

    def test_wilder_atr_uses_sma_seed_then_rma(self):
        atr = WilderAtr(period=2)

        self.assertIsNone(atr.update(10.0, 8.0, 9.0))
        self.assertEqual(atr.update(13.0, 9.0, 12.0), 3.0)
        self.assertEqual(atr.update(14.0, 10.0, 11.0), 3.5)

    def test_atr_trend_uses_previous_lines_for_direction(self):
        state = AtrTrendState(factor=1, period=1)

        self.assertEqual(state.update(11.0, 9.0, 10.0), 8.0)
        self.assertEqual(state.update(13.0, 11.0, 12.0), 9.0)
        self.assertEqual(state.update(9.0, 7.0, 8.0), 13.0)
        self.assertEqual(state.trend, -1)

    def test_signal_direction_and_channel_exits_match_source(self):
        long_signal = evaluate_signals(
            close=106.0,
            midpoint=94.0,
            t3=100.0,
            primary_trend_line=102.0,
            fast_trend_line=104.0,
            channel_fraction=0.05,
        )
        short_signal = evaluate_signals(
            close=94.0,
            midpoint=106.0,
            t3=100.0,
            primary_trend_line=98.0,
            fast_trend_line=96.0,
            channel_fraction=0.05,
        )

        self.assertTrue(long_signal.long_entry)
        self.assertFalse(long_signal.short_entry)
        self.assertTrue(long_signal.long_exit)
        self.assertTrue(short_signal.short_entry)
        self.assertFalse(short_signal.long_entry)
        self.assertTrue(short_signal.short_exit)

    def test_signal_comparisons_are_strict(self):
        signal = evaluate_signals(
            close=100.0,
            midpoint=95.0,
            t3=100.0,
            primary_trend_line=100.0,
            fast_trend_line=100.0,
            channel_fraction=0.05,
        )

        self.assertFalse(signal.long_entry)
        self.assertFalse(signal.short_entry)
        self.assertFalse(signal.long_exit)
        self.assertFalse(signal.short_exit)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrT3MovingAverageConfig])
        self.assertEqual(strategies, [AtrT3MovingAverage])



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
