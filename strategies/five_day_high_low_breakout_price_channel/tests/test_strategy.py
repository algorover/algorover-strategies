from __future__ import annotations

import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.five_day_high_low_breakout_price_channel import __all__
from strategies.five_day_high_low_breakout_price_channel.strategy import ChannelLevels
from strategies.five_day_high_low_breakout_price_channel.strategy import DailyChannel
from strategies.five_day_high_low_breakout_price_channel.strategy import source_entry_signal
from strategies.five_day_high_low_breakout_price_channel.strategy import source_should_exit


class DailyChannelTest(unittest.TestCase):
    def test_levels_use_only_five_completed_days(self) -> None:
        channel = DailyChannel(5)
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        daily_ranges = [(10.0, 5.0), (14.0, 8.0), (12.0, 4.0), (11.0, 7.0), (13.0, 6.0)]
        for offset, (high, low) in enumerate(daily_ranges):
            self.assertIsNone(channel.update(start + timedelta(days=offset), high, low))
        levels = channel.update(start + timedelta(days=5), 100.0, 1.0)
        self.assertEqual(levels, ChannelLevels(14.0, 13.0, 4.0, 5.0))

    def test_intraday_updates_do_not_enter_completed_window(self) -> None:
        channel = DailyChannel(2)
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        channel.update(start, 10.0, 8.0)
        channel.update(start + timedelta(hours=4), 12.0, 7.0)
        channel.update(start + timedelta(days=1), 11.0, 6.0)
        levels = channel.update(start + timedelta(days=2), 50.0, 1.0)
        self.assertEqual(levels, ChannelLevels(12.0, 11.0, 6.0, 7.0))


class SourceRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.levels = ChannelLevels(100.0, 95.0, 80.0, 85.0)

    def test_long_breakout_preserves_threshold_and_reference_levels(self) -> None:
        self.assertIsNone(source_entry_signal(100.299, self.levels, hour=12))
        signal = source_entry_signal(100.3, self.levels, hour=12)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, "BUY")
        self.assertEqual(signal.stop_level, 95.0)
        self.assertAlmostEqual(signal.take_profit_level, 100.8)

    def test_short_breakout_preserves_direction_and_time_gate(self) -> None:
        signal = source_entry_signal(79.76, self.levels, hour=8)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, "SELL")
        self.assertEqual(signal.stop_level, 85.0)
        self.assertAlmostEqual(signal.take_profit_level, 79.36)
        self.assertIsNone(source_entry_signal(79.0, self.levels, hour=13))

    def test_long_and_short_exits_use_strict_source_comparisons(self) -> None:
        self.assertFalse(source_should_exit("LONG", 95.0, self.levels, hour=12))
        self.assertTrue(source_should_exit("LONG", 94.99, self.levels, hour=12))
        self.assertFalse(source_should_exit("LONG", 100.8, self.levels, hour=12))
        self.assertTrue(source_should_exit("LONG", 100.81, self.levels, hour=12))
        self.assertFalse(source_should_exit("SHORT", 85.0, self.levels, hour=12))
        self.assertTrue(source_should_exit("SHORT", 85.01, self.levels, hour=12))
        self.assertFalse(source_should_exit("SHORT", 79.36, self.levels, hour=12))
        self.assertTrue(source_should_exit("SHORT", 79.35, self.levels, hour=12))

    def test_source_hour_fourteen_forces_exit(self) -> None:
        self.assertTrue(source_should_exit("LONG", 100.0, self.levels, hour=14))
        self.assertTrue(source_should_exit("SHORT", 80.0, self.levels, hour=14))


class PackageExportsTest(unittest.TestCase):
    def test_package_exposes_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.five_day_high_low_breakout_price_channel as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)


if __name__ == "__main__":
    unittest.main()
