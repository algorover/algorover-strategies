from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ai_trend_predictor as strategy_package
from strategies.ai_trend_predictor.strategy import AITrendPredictorConfig
from strategies.ai_trend_predictor.strategy import crossover_signals
from strategies.ai_trend_predictor.strategy import pearson_correlation


class AITrendPredictorTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]

        self.assertEqual(strategy_package.__all__, ["AITrendPredictor", "AITrendPredictorConfig"])
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_are_preserved(self) -> None:
        config = AITrendPredictorConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )

        self.assertEqual(config.length_a, 24)
        self.assertEqual(config.length_b, 192)
        self.assertEqual(config.length_c, 10)
        self.assertEqual(config.future_length, 5)

    def test_pearson_correlation_matches_positive_and_negative_series(self) -> None:
        self.assertAlmostEqual(pearson_correlation((2.0, 4.0, 6.0), (1.0, 2.0, 3.0)), 1.0)
        self.assertAlmostEqual(pearson_correlation((3.0, 2.0, 1.0), (1.0, 2.0, 3.0)), -1.0)

    def test_pearson_correlation_is_undefined_for_constant_range(self) -> None:
        self.assertIsNone(pearson_correlation((2.0, 2.0, 2.0), (1.0, 2.0, 3.0)))

    def test_long_signal_requires_probability_above_threshold_and_cross(self) -> None:
        self.assertEqual(
            crossover_signals(
                previous_close=99.0,
                previous_sma=100.0,
                close=101.0,
                sma=100.0,
                probability_average=0.6,
            ),
            (True, False),
        )
        self.assertEqual(
            crossover_signals(
                previous_close=99.0,
                previous_sma=100.0,
                close=101.0,
                sma=100.0,
                probability_average=0.51,
            ),
            (False, False),
        )

    def test_short_signal_requires_probability_below_threshold_and_cross(self) -> None:
        self.assertEqual(
            crossover_signals(
                previous_close=101.0,
                previous_sma=100.0,
                close=99.0,
                sma=100.0,
                probability_average=0.4,
            ),
            (False, True),
        )
        self.assertEqual(
            crossover_signals(
                previous_close=101.0,
                previous_sma=100.0,
                close=99.0,
                sma=100.0,
                probability_average=0.51,
            ),
            (False, False),
        )


if __name__ == "__main__":
    unittest.main()
