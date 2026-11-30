import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.mean_reversion_incremental_entry import (
    MeanReversionIncrementalEntry,
    MeanReversionIncrementalEntryConfig,
)


class MeanReversionIncrementalEntryTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MeanReversionIncrementalEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_length=30,
            initial_percent=5.0,
            percent_step=1.0,
        )
        strategy = MeanReversionIncrementalEntry(config)

        self.assertEqual(strategy.config.ma_length, 30)
        self.assertEqual(strategy.config.initial_percent, 5.0)
        self.assertEqual(strategy.config.percent_step, 1.0)

    def test_directional_initial_and_incremental_signals(self):
        trigger = MeanReversionIncrementalEntry._entry_trigger

        self.assertTrue(trigger(95.0, 100.0, 5.0, seek_lower=True))
        self.assertFalse(trigger(95.01, 100.0, 5.0, seek_lower=True))
        self.assertTrue(trigger(94.05, 95.0, 1.0, seek_lower=True))
        self.assertTrue(trigger(105.0, 100.0, 5.0, seek_lower=False))
        self.assertFalse(trigger(104.99, 100.0, 5.0, seek_lower=False))
        self.assertTrue(trigger(106.06, 105.0, 1.0, seek_lower=False))

    def test_positions_close_when_price_returns_to_average(self):
        should_close = MeanReversionIncrementalEntry._should_close

        self.assertTrue(should_close(is_long=True, is_short=False, close=100.0, ma=100.0))
        self.assertFalse(should_close(is_long=True, is_short=False, close=99.99, ma=100.0))
        self.assertTrue(should_close(is_long=False, is_short=True, close=100.0, ma=100.0))
        self.assertFalse(should_close(is_long=False, is_short=True, close=100.01, ma=100.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = MeanReversionIncrementalEntryConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            ma_length=strategy_payload["ma_length"],
            initial_percent=strategy_payload["initial_percent"],
            percent_step=strategy_payload["percent_step"],
            order_quantity=strategy_payload["order_quantity"],
            warmup_days=strategy_payload["warmup_days"],
        )

        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.ma_length, 0)
        self.assertGreater(config.initial_percent, 0.0)
        self.assertGreater(config.percent_step, 0.0)
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_length)

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("mean_reversion_incremental_entry", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
