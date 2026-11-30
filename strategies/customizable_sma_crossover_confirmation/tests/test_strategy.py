import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.customizable_sma_crossover_confirmation import (
    CustomizableSmaCrossoverConfirmation,
    CustomizableSmaCrossoverConfirmationConfig,
)
from strategies.customizable_sma_crossover_confirmation.strategy import calculate_signals


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = CustomizableSmaCrossoverConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            short_length=20,
            long_length=50,
        )
        strategy = CustomizableSmaCrossoverConfirmation(config)
        self.assertEqual(config.short_length, 20)
        self.assertEqual(config.long_length, 50)
        self.assertIsInstance(strategy, Strategy)

    def test_executable_signal_uses_current_long_sma(self):
        buy, sell = calculate_signals(
            previous_close=99.0,
            previous_short_sma=100.0,
            close=103.0,
            short_sma=101.0,
            long_sma=102.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

        buy, sell = calculate_signals(
            previous_close=103.0,
            previous_short_sma=102.0,
            close=99.0,
            short_sma=101.0,
            long_sma=100.0,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

    def test_unused_confirmation_does_not_suppress_source_entry(self):
        buy, _ = calculate_signals(
            previous_close=99.0,
            previous_short_sma=100.0,
            close=103.0,
            short_sma=101.0,
            long_sma=102.0,
        )
        self.assertTrue(buy)
        self.assertLess(99.0, 102.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = CustomizableSmaCrossoverConfirmationConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            short_length=strategy_values["short_length"],
            long_length=strategy_values["long_length"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.short_length, 0)
        self.assertGreater(config.long_length, 0)
        self.assertGreaterEqual(config.warmup_days * 12, config.long_length)

    def test_discovery_and_exports(self):
        descriptor = resolve_strategy(
            "customizable_sma_crossover_confirmation",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, CustomizableSmaCrossoverConfirmationConfig)
        self.assertIs(descriptor.strategy_cls, CustomizableSmaCrossoverConfirmation)
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))


if __name__ == "__main__":
    unittest.main()
