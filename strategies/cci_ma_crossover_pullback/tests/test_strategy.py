from __future__ import annotations

import inspect
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_ma_crossover_pullback as package
from strategies.cci_ma_crossover_pullback.strategy import CciMaCrossoverPullback
from strategies.cci_ma_crossover_pullback.strategy import CciMaCrossoverPullbackConfig


def _strategy() -> CciMaCrossoverPullback:
    return CciMaCrossoverPullback(
        CciMaCrossoverPullbackConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        ),
    )


class PackageTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [CciMaCrossoverPullbackConfig])
        self.assertEqual(concrete_strategies, [CciMaCrossoverPullback])

    def test_flat_warmup_does_not_emit_signal(self) -> None:
        strategy = _strategy()
        signals = [strategy._update_values(100.0, 100.0, 100.0, 100.0) for _ in range(40)]
        self.assertEqual(set(signals), {(False, False)})

    def test_bullish_pullback_emits_only_long_signal(self) -> None:
        strategy = _strategy()
        for offset in range(45):
            price = 100.0 + offset
            strategy._update_values(price, price + 1.0, price - 1.0, price)
        strategy._update_values(120.0, 121.0, 118.0, 119.0)
        self.assertEqual(strategy._update_values(110.0, 112.0, 90.0, 111.0), (True, False))

    def test_bearish_rally_emits_only_short_signal(self) -> None:
        strategy = _strategy()
        for offset in range(45):
            price = 150.0 - offset
            strategy._update_values(price, price + 1.0, price - 1.0, price)
        strategy._update_values(130.0, 132.0, 128.0, 131.0)
        self.assertEqual(strategy._update_values(140.0, 160.0, 138.0, 139.0), (False, True))

    def test_reset_clears_all_price_state(self) -> None:
        strategy = _strategy()
        strategy._update_values(99.0, 101.0, 98.0, 100.0)
        strategy.on_reset()
        self.assertIsNone(strategy._previous_close)
        self.assertIsNone(strategy._previous_hlc3)
        self.assertEqual(len(strategy._hlc3_values), 0)


if __name__ == "__main__":
    unittest.main()
