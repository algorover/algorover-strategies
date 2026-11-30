from __future__ import annotations

import unittest
from collections import deque

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.hull_4ema import Hull4Ema
from strategies.hull_4ema import Hull4EmaConfig
from strategies.hull_4ema.strategy import _wma


class Hull4EmaTests(unittest.TestCase):
    def _strategy(self, hma_length: int = 3) -> Hull4Ema:
        config = Hull4EmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            hma_length=hma_length,
        )
        return Hull4Ema(config)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.hull_4ema as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [Hull4EmaConfig])
        self.assertEqual(strategies, [Hull4Ema])

    def test_source_defaults_and_bar_semantics(self) -> None:
        strategy = self._strategy(hma_length=21)
        self.assertEqual(strategy.config.hma_length, 21)
        self.assertEqual(strategy.config.warmup_days, 1)
        self.assertEqual(str(strategy.signal_bar_type), "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")

    def test_wma_matches_pine_weighting(self) -> None:
        self.assertEqual(_wma(deque([1.0, 2.0, 3.0]), 3), 14.0 / 6.0)
        self.assertIsNone(_wma(deque([1.0, 2.0]), 3))

    def test_extrema_crossings_emit_both_directions(self) -> None:
        strategy = self._strategy()
        prices = [5, 4, 3, 4, 5, 4, 3, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4]
        signals = [strategy._update_price(price) for price in prices]
        self.assertIn((True, False), signals)
        self.assertIn((False, True), signals)

    def test_reset_clears_signal_state(self) -> None:
        strategy = self._strategy()
        for price in [5, 4, 3, 4, 5, 4]:
            strategy._update_price(price)
        strategy.on_reset()
        self.assertEqual(list(strategy._prices), [])
        self.assertEqual(list(strategy._hma_history), [])
        self.assertIsNone(strategy._saved_min)
        self.assertIsNone(strategy._saved_max)


if __name__ == "__main__":
    unittest.main()
