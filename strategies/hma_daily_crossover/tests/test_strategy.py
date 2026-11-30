from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hma_daily_crossover.strategy import HmaDailyCrossover
from strategies.hma_daily_crossover.strategy import HmaDailyCrossoverConfig
from strategies.hma_daily_crossover.strategy import _should_close
from strategies.hma_daily_crossover.strategy import _signal_direction
from strategies.hma_daily_crossover.strategy import _source_value


class HmaDailyCrossoverTests(unittest.TestCase):
    def _config(self, **overrides) -> HmaDailyCrossoverConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return HmaDailyCrossoverConfig(**values)

    def test_defaults_preserve_fmz_numeric_inputs(self) -> None:
        config = self._config()
        self.assertEqual(config.hma_period, 14)
        self.assertEqual(config.stop_loss_quote, -0.05)
        self.assertEqual(config.target_profit_quote, 0.05)
        self.assertEqual(config.notional_fraction, 0.01)
        self.assertEqual(config.source, "open")

    def test_strategy_constructs_with_compiled_hma(self) -> None:
        strategy = HmaDailyCrossover(self._config())
        self.assertIsNotNone(strategy)

    def test_all_pine_source_variants(self) -> None:
        ohlc = (10.0, 14.0, 8.0, 12.0)
        self.assertEqual(_source_value("open", *ohlc), 10.0)
        self.assertEqual(_source_value("high", *ohlc), 14.0)
        self.assertEqual(_source_value("low", *ohlc), 8.0)
        self.assertEqual(_source_value("close", *ohlc), 12.0)
        self.assertEqual(_source_value("hl2", *ohlc), 11.0)
        self.assertEqual(_source_value("hlc3", *ohlc), 34.0 / 3.0)
        self.assertEqual(_source_value("hlcc4", *ohlc), 11.5)
        self.assertEqual(_source_value("ohlc4", *ohlc), 11.0)

    def test_rejects_nonnegative_stop_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be negative"):
            HmaDailyCrossover(self._config(stop_loss_quote=0.05))

    def test_signal_direction_preserves_fmz_comparisons(self) -> None:
        self.assertEqual(_signal_direction(12.0, 11.0, 13.0, 12.0, 11.0, 10.0), (True, False))
        self.assertEqual(_signal_direction(8.0, 9.0, 7.0, 8.0, 9.0, 10.0), (False, True))
        self.assertEqual(_signal_direction(12.0, 11.0, 13.0, 12.0, 9.0, 10.0), (False, False))

    def test_exit_thresholds_are_strict(self) -> None:
        self.assertFalse(_should_close(-0.05, -0.05, 0.05))
        self.assertFalse(_should_close(0.05, -0.05, 0.05))
        self.assertTrue(_should_close(-0.051, -0.05, 0.05))
        self.assertTrue(_should_close(0.051, -0.05, 0.05))

    def test_daily_open_tracks_two_completed_days(self) -> None:
        strategy = HmaDailyCrossover(self._config())
        day_ns = 86_400_000_000_000
        self.assertEqual(strategy._update_daily_source(day_ns, 10.0, 12.0, 9.0, 11.0), 10.0)
        self.assertEqual(strategy._update_daily_source(day_ns + 3_600_000_000_000, 11.0, 13.0, 10.0, 12.0), 10.0)
        self.assertEqual(strategy._update_daily_source(2 * day_ns, 20.0, 22.0, 19.0, 21.0), 20.0)
        self.assertEqual(strategy._update_daily_source(3 * day_ns, 30.0, 32.0, 29.0, 31.0), 30.0)
        self.assertEqual(list(strategy._completed_daily_sources), [10.0, 20.0])


if __name__ == "__main__":
    unittest.main()
