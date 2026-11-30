import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_moving_average_crossover import TripleMovingAverageCrossover
from strategies.triple_moving_average_crossover import TripleMovingAverageCrossoverConfig
from strategies.triple_moving_average_crossover.strategy import _SimpleMovingAverage
from strategies.triple_moving_average_crossover.strategy import _cross_signals


class TripleMovingAverageCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TripleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            short_period=7,
            medium_period=25,
            long_period=99,
            backtest_start_year=2020,
        )
        strategy = TripleMovingAverageCrossover(config)

        self.assertEqual(strategy.config.short_period, 7)
        self.assertEqual(strategy.config.medium_period, 25)
        self.assertEqual(strategy.config.long_period, 99)
        self.assertEqual(strategy.config.backtest_start_year, 2020)

    def test_simple_moving_average_uses_requested_window(self):
        indicator = _SimpleMovingAverage(3)

        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertEqual(indicator.update(3.0), 2.0)
        self.assertEqual(indicator.update(6.0), 11.0 / 3.0)

    def test_cross_signals_preserve_fmz_direction(self):
        self.assertEqual(_cross_signals(10.0, 10.0, 11.0, 10.0), (True, False))
        self.assertEqual(_cross_signals(10.0, 10.0, 9.0, 10.0), (False, True))
        self.assertEqual(_cross_signals(9.0, 10.0, 9.5, 10.0), (False, False))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = TripleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            short_period=strategy_values["short_period"],
            medium_period=strategy_values["medium_period"],
            long_period=strategy_values["long_period"],
            backtest_start_year=strategy_values["backtest_start_year"],
            order_quantity=strategy_values["order_quantity"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.short_period, config.medium_period)
        self.assertLess(config.medium_period, config.long_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.long_period)

    def test_reset_recreates_indicator_state(self):
        config = TripleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TripleMovingAverageCrossover(config)
        original_short = strategy._short

        strategy.on_reset()

        self.assertIsNot(strategy._short, original_short)
        self.assertIsNone(strategy._previous_short)


if __name__ == "__main__":
    unittest.main()
