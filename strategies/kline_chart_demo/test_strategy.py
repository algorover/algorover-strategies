import inspect
import unittest

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.kline_chart_demo as strategy_package
from strategies.kline_chart_demo.strategy import _candle_signal
from strategies.kline_chart_demo.strategy import _close_amount


class KLineChartDemoTest(unittest.TestCase):
    def test_candle_signal_preserves_fmz_direction(self) -> None:
        self.assertEqual(_candle_signal(100.0, 101.0), "long")
        self.assertEqual(_candle_signal(101.0, 100.0), "closelong")
        self.assertIsNone(_candle_signal(100.0, 100.0))

    def test_close_amount_cannot_open_or_reverse_short(self) -> None:
        self.assertEqual(_close_amount(1.5, 3.0), 1.5)
        self.assertEqual(_close_amount(1.5, 0.5), 0.5)
        self.assertIsNone(_close_amount(1.5, 0.0))
        self.assertIsNone(_close_amount(1.5, -2.0))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(strategy_package).values()
            if inspect.isclass(value)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(strategy_package).values()
            if inspect.isclass(value)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(len(concrete_configs), 1)
        self.assertEqual(len(concrete_strategies), 1)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("kline_chart_demo", strategies_root=Path(__file__).resolve().parents[1])

        self.assertIs(descriptor.strategy_cls, strategy_package.KLineChartDemo)
        self.assertIs(descriptor.config_cls, strategy_package.KLineChartDemoConfig)


if __name__ == "__main__":
    unittest.main()
