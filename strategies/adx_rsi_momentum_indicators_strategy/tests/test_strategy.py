from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.adx_rsi_momentum_indicators_strategy as strategy_package
from strategies.adx_rsi_momentum_indicators_strategy.strategy import SourceAdx
from strategies.adx_rsi_momentum_indicators_strategy.strategy import SourceBollingerBands
from strategies.adx_rsi_momentum_indicators_strategy.strategy import SourceRsi
from strategies.adx_rsi_momentum_indicators_strategy.strategy import source_signal


class SourceIndicatorTest(unittest.TestCase):
    def test_rsi_uses_wilder_average_and_source_zero_loss_rule(self) -> None:
        rsi = SourceRsi(period=3)
        for close in (10.0, 11.0, 12.0):
            rsi.update(close)
            self.assertFalse(rsi.initialized)
        rsi.update(13.0)
        self.assertTrue(rsi.initialized)
        self.assertEqual(rsi.value, 100.0)

    def test_adx_requires_both_wilder_warmups(self) -> None:
        adx = SourceAdx(di_length=14, smoothing=14)
        for index in range(27):
            price = 100.0 + index
            adx.update(price + 1.0, price - 1.0, price)
            self.assertFalse(adx.initialized)
        adx.update(128.0, 126.0, 127.0)
        self.assertTrue(adx.initialized)
        self.assertAlmostEqual(adx.value or 0.0, 100.0)

    def test_bollinger_bands_use_population_deviation(self) -> None:
        bands = SourceBollingerBands(period=4, multiplier=2.0)
        for close in (1.0, 2.0, 3.0, 4.0):
            bands.update(close)
        self.assertEqual(bands.middle, 2.5)
        self.assertAlmostEqual(bands.upper or 0.0, 4.73606797749979)
        self.assertAlmostEqual(bands.lower or 0.0, 0.2639320225002102)


class SourceSignalTest(unittest.TestCase):
    def test_long_signal_preserves_all_strict_source_conditions(self) -> None:
        self.assertEqual(
            source_signal(
                previous_rsi=30.0,
                rsi=31.0,
                adx=32.01,
                low=89.0,
                high=100.0,
                lower_band=90.0,
                upper_band=110.0,
                oversold=30.0,
                overbought=70.0,
                adx_entry_level=32.0,
            ),
            1,
        )

    def test_short_signal_preserves_all_strict_source_conditions(self) -> None:
        self.assertEqual(
            source_signal(
                previous_rsi=70.0,
                rsi=69.0,
                adx=40.0,
                low=100.0,
                high=111.0,
                lower_band=90.0,
                upper_band=110.0,
                oversold=30.0,
                overbought=70.0,
                adx_entry_level=32.0,
            ),
            -1,
        )

    def test_threshold_input_does_not_replace_hardcoded_adx_gate(self) -> None:
        self.assertEqual(
            source_signal(
                previous_rsi=30.0,
                rsi=31.0,
                adx=21.0,
                low=89.0,
                high=100.0,
                lower_band=90.0,
                upper_band=110.0,
                oversold=30.0,
                overbought=70.0,
                adx_entry_level=32.0,
            ),
            0,
        )

    def test_band_and_crossing_comparisons_are_strict(self) -> None:
        self.assertEqual(
            source_signal(
                previous_rsi=30.0,
                rsi=31.0,
                adx=32.0,
                low=90.0,
                high=110.0,
                lower_band=90.0,
                upper_band=110.0,
                oversold=30.0,
                overbought=70.0,
                adx_entry_level=32.0,
            ),
            0,
        )


class PackageExportTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)


if __name__ == "__main__":
    unittest.main()
