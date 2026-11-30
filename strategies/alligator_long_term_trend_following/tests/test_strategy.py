from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.alligator_long_term_trend_following as package
from strategies.alligator_long_term_trend_following.strategy import AlligatorLongTermTrendFollowing
from strategies.alligator_long_term_trend_following.strategy import AlligatorLongTermTrendFollowingConfig
from strategies.alligator_long_term_trend_following.strategy import AlligatorState
from strategies.alligator_long_term_trend_following.strategy import PineSmma


class AlligatorLongTermTrendFollowingTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = AlligatorLongTermTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.jaw_period, 13)
        self.assertEqual(config.jaw_shift, 8)
        self.assertEqual(config.teeth_period, 8)
        self.assertEqual(config.teeth_shift, 5)
        self.assertEqual(config.lips_period, 5)
        self.assertEqual(config.lips_shift, 3)
        self.assertIsNotNone(AlligatorLongTermTrendFollowing(config))

    def test_smma_uses_sma_seed_then_recursive_updates(self):
        smma = PineSmma(period=3)

        self.assertIsNone(smma.update(1.0))
        self.assertIsNone(smma.update(2.0))
        self.assertEqual(smma.update(6.0), 3.0)
        self.assertEqual(smma.update(9.0), 5.0)

    def test_rising_bars_trigger_source_long_condition_after_warmup(self):
        state = AlligatorState(
            jaw_period=13,
            jaw_shift=8,
            teeth_period=8,
            teeth_shift=5,
            lips_period=5,
            lips_shift=3,
        )

        signal = None
        for index in range(30):
            price = 100.0 + index
            signal = state.update(high=price + 1.0, low=price, close=price + 0.5)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertTrue(signal.long_entry)
        self.assertFalse(signal.long_exit)

    def test_close_below_shifted_jaw_triggers_exit(self):
        state = AlligatorState(
            jaw_period=2,
            jaw_shift=1,
            teeth_period=2,
            teeth_shift=1,
            lips_period=2,
            lips_shift=1,
        )
        for index in range(8):
            price = 100.0 + index
            state.update(high=price + 1.0, low=price, close=price + 0.5)

        signal = state.update(high=91.0, low=89.0, close=90.0)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertTrue(signal.long_exit)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AlligatorLongTermTrendFollowingConfig])
        self.assertEqual(strategies, [AlligatorLongTermTrendFollowing])


if __name__ == "__main__":
    unittest.main()
