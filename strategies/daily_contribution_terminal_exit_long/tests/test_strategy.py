import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_contribution_terminal_exit_long.strategy import (
    DailyContributionTerminalExitLong,
    DailyContributionTerminalExitLongConfig,
    terminal_exit_bar_index,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyContributionTerminalExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyContributionTerminalExitLong(config)
        self.assertEqual(strategy.config.order_fraction, 0.002)

    def test_terminal_exit_bar_index(self):
        self.assertEqual(terminal_exit_bar_index(90, 2), 87)

    def test_advance_bars_without_exception(self):
        config = DailyContributionTerminalExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            expected_backtest_bars=12,
            terminal_exit_bars=2,
            warmup_days=0,
        )
        strategy = DailyContributionTerminalExitLong(config)
        for _ in range(12):
            strategy._bar_index += 1


if __name__ == "__main__":
    unittest.main()
