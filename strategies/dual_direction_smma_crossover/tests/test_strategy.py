from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_direction_smma_crossover as package
from strategies.dual_direction_smma_crossover.strategy import DualDirectionSmmaCrossover
from strategies.dual_direction_smma_crossover.strategy import DualDirectionSmmaCrossoverConfig
from strategies.dual_direction_smma_crossover.strategy import PineRma
from strategies.dual_direction_smma_crossover.strategy import PineSmma
from strategies.dual_direction_smma_crossover.strategy import SmmaCrossoverState


class DualDirectionSmmaCrossoverTests(unittest.TestCase):
    def test_config_preserves_source_numeric_defaults(self):
        config = DualDirectionSmmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.smma_length, 17)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 0.75)
        self.assertEqual(config.long_take_profit_points, 1150.0)
        self.assertEqual(config.short_take_profit_points, 1500.0)
        self.assertEqual(config.position_size_pct, 200.0)
        self.assertIsNotNone(DualDirectionSmmaCrossover(config))

    def test_smma_uses_sma_seed_then_recursive_updates(self):
        smma = PineSmma(period=3)

        self.assertIsNone(smma.update(1.0))
        self.assertIsNone(smma.update(2.0))
        self.assertEqual(smma.update(6.0), 3.0)
        self.assertEqual(smma.update(9.0), 5.0)

    def test_rma_uses_sma_seed_then_recursive_updates(self):
        rma = PineRma(period=3)

        self.assertIsNone(rma.update(3.0))
        self.assertIsNone(rma.update(6.0))
        self.assertEqual(rma.update(9.0), 6.0)
        self.assertEqual(rma.update(12.0), 8.0)

    def test_crossovers_set_directional_fixed_targets_and_atr_stops(self):
        state = SmmaCrossoverState(
            smma_length=3,
            atr_length=3,
            atr_multiplier=0.75,
            long_take_profit_points=1150.0,
            short_take_profit_points=1500.0,
        )
        for close in (10.0, 10.0, 10.0):
            state.update(high=close + 1.0, low=close - 1.0, close=close)

        long_signal = state.update(high=13.0, low=11.0, close=12.0)
        self.assertIsNotNone(long_signal)
        assert long_signal is not None
        self.assertTrue(long_signal.long_entry)
        self.assertFalse(long_signal.short_entry)
        self.assertEqual(long_signal.long_take_profit, 1162.0)
        self.assertAlmostEqual(long_signal.long_stop, 8.916666666666666)

        short_signal = state.update(high=9.0, low=7.0, close=8.0)
        self.assertIsNotNone(short_signal)
        assert short_signal is not None
        self.assertFalse(short_signal.long_entry)
        self.assertTrue(short_signal.short_entry)
        self.assertEqual(short_signal.short_take_profit, -1492.0)
        self.assertAlmostEqual(short_signal.short_stop, 12.194444444444445)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DualDirectionSmmaCrossoverConfig])
        self.assertEqual(strategies, [DualDirectionSmmaCrossover])


if __name__ == "__main__":
    unittest.main()
