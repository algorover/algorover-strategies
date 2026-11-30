from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.heikin_ashi_high_low_channel import __all__
from strategies.heikin_ashi_high_low_channel.strategy import HeikinAshiHighLowChannel
from strategies.heikin_ashi_high_low_channel.strategy import HeikinAshiHighLowChannelConfig
from strategies.heikin_ashi_high_low_channel.strategy import _HeikinAshiChannel
from strategies.heikin_ashi_high_low_channel.strategy import channel_signal


class SignalTest(unittest.TestCase):
    def test_source_actions_are_long_entry_and_long_exit(self) -> None:
        self.assertEqual(channel_signal(11.0, 10.0, 8.0), "ENTER_LONG")
        self.assertEqual(channel_signal(7.0, 10.0, 8.0), "EXIT_LONG")
        self.assertIsNone(channel_signal(9.0, 10.0, 8.0))


class IndicatorTest(unittest.TestCase):
    def test_default_mode_uses_recursive_heikin_ashi_values(self) -> None:
        indicator = _HeikinAshiChannel(2, 2, True)
        indicator.update_raw(10.0, 14.0, 8.0, 12.0)
        indicator.update_raw(20.0, 24.0, 18.0, 22.0)

        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.close, 21.0)
        self.assertEqual(indicator.upper, 19.0)
        self.assertEqual(indicator.lower, 9.5)

    def test_disabled_mode_uses_regular_bar_prices(self) -> None:
        indicator = _HeikinAshiChannel(2, 2, False)
        indicator.update_raw(10.0, 14.0, 8.0, 12.0)
        indicator.update_raw(20.0, 24.0, 18.0, 22.0)

        self.assertEqual(indicator.close, 22.0)
        self.assertEqual(indicator.upper, 19.0)
        self.assertEqual(indicator.lower, 13.0)

    def test_periods_warm_up_independently_and_reset_clears_state(self) -> None:
        indicator = _HeikinAshiChannel(2, 3, True)
        for value in (10.0, 11.0):
            indicator.update_raw(value, value + 2.0, value - 2.0, value + 1.0)
        self.assertFalse(indicator.initialized)
        indicator.update_raw(12.0, 14.0, 10.0, 13.0)
        self.assertTrue(indicator.initialized)
        indicator.reset()
        self.assertFalse(indicator.initialized)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["HeikinAshiHighLowChannel", "HeikinAshiHighLowChannelConfig"],
        )
        self.assertTrue(issubclass(HeikinAshiHighLowChannelConfig, StrategyConfig))
        self.assertTrue(issubclass(HeikinAshiHighLowChannel, Strategy))

    def test_config_preserves_source_defaults(self) -> None:
        config = HeikinAshiHighLowChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual((config.high_ma_period, config.low_ma_period), (5, 5))
        self.assertTrue(config.use_heikin_ashi)
        self.assertEqual(config.order_fraction, 0.061146)


if __name__ == "__main__":
    unittest.main()
