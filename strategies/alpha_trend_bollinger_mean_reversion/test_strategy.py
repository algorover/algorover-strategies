from __future__ import annotations

import unittest

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.alpha_trend_bollinger_mean_reversion import AlphaTrendBollingerConfig
from strategies.alpha_trend_bollinger_mean_reversion import AlphaTrendBollingerStrategy
from strategies.alpha_trend_bollinger_mean_reversion.strategy import BollingerBands
from strategies.alpha_trend_bollinger_mean_reversion.strategy import RelativeStrengthIndex
from strategies.alpha_trend_bollinger_mean_reversion.strategy import entry_signal


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_deviation(self) -> None:
        indicator = BollingerBands(period=4, multiplier=2.0)
        for close in (1.0, 2.0, 3.0, 4.0):
            indicator.update(close)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.5 + 2.0 * (1.25 ** 0.5))
        self.assertAlmostEqual(indicator.lower or 0.0, 2.5 - 2.0 * (1.25 ** 0.5))

    def test_rsi_uses_wilder_smoothing(self) -> None:
        indicator = RelativeStrengthIndex(period=3)
        for close in (10.0, 12.0, 11.0, 14.0):
            indicator.update(close)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 5.0 / 1.0))
        indicator.update(13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + (10.0 / 9.0) / (5.0 / 9.0)))


class SourceSignalTest(unittest.TestCase):
    def test_dual_upper_crossover_opens_long(self) -> None:
        signal = entry_signal(
            previous_close=99.0,
            close=104.0,
            previous_upper=100.0,
            upper=103.0,
            previous_lower=90.0,
            lower=91.0,
            alpha_two_bars_ago=98.0,
            previous_alpha=98.0,
            alpha=99.0,
        )
        self.assertEqual(signal, 1)

    def test_dual_lower_crossunder_opens_short(self) -> None:
        signal = entry_signal(
            previous_close=101.0,
            close=96.0,
            previous_upper=110.0,
            upper=109.0,
            previous_lower=100.0,
            lower=97.0,
            alpha_two_bars_ago=102.0,
            previous_alpha=102.0,
            alpha=101.0,
        )
        self.assertEqual(signal, -1)

    def test_price_cross_without_alpha_cross_has_no_entry(self) -> None:
        signal = entry_signal(
            previous_close=99.0,
            close=104.0,
            previous_upper=100.0,
            upper=103.0,
            previous_lower=90.0,
            lower=91.0,
            alpha_two_bars_ago=97.0,
            previous_alpha=98.0,
            alpha=99.0,
        )
        self.assertEqual(signal, 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.alpha_trend_bollinger_mean_reversion as package

        self.assertEqual(
            package.__all__,
            ["AlphaTrendBollingerConfig", "AlphaTrendBollingerStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("alpha_trend_bollinger_mean_reversion", strategies_root=Path(__file__).resolve().parents[1])
        self.assertIs(descriptor.config_cls, AlphaTrendBollingerConfig)
        self.assertIs(descriptor.strategy_cls, AlphaTrendBollingerStrategy)


if __name__ == "__main__":
    unittest.main()
