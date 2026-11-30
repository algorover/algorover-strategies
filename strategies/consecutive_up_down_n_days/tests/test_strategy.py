import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.consecutive_up_down_n_days import ConsecutiveUpDownNDays
from strategies.consecutive_up_down_n_days import ConsecutiveUpDownNDaysConfig


class ConsecutiveUpDownNDaysTests(unittest.TestCase):
    def setUp(self) -> None:
        config = ConsecutiveUpDownNDaysConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL"),
            consecutive_bars_up=2,
            consecutive_bars_down=2,
        )
        self.strategy = ConsecutiveUpDownNDays(config)

    def test_config_defaults_preserve_fmz_parameters(self) -> None:
        config = ConsecutiveUpDownNDaysConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.consecutive_bars_up, 1)
        self.assertEqual(config.consecutive_bars_down, 1)

    def test_consecutive_rises_emit_buy_signal(self) -> None:
        self.assertEqual(self.strategy._update_sequence(100.0), (False, False))
        self.assertEqual(self.strategy._update_sequence(101.0), (False, False))
        self.assertEqual(self.strategy._update_sequence(102.0), (True, False))

    def test_consecutive_falls_emit_sell_signal(self) -> None:
        self.assertEqual(self.strategy._update_sequence(102.0), (False, False))
        self.assertEqual(self.strategy._update_sequence(101.0), (False, False))
        self.assertEqual(self.strategy._update_sequence(100.0), (False, True))

    def test_equal_close_resets_both_sequences(self) -> None:
        self.strategy._update_sequence(100.0)
        self.strategy._update_sequence(101.0)
        self.assertEqual(self.strategy._update_sequence(101.0), (False, False))
        self.assertEqual(self.strategy._update_sequence(102.0), (False, False))

    def test_reset_clears_sequence_and_resting_stops(self) -> None:
        self.strategy._update_sequence(100.0)
        self.strategy._buy_stop = 102.0
        self.strategy._sell_stop = 98.0
        self.strategy.on_reset()
        self.assertEqual(self.strategy._update_sequence(101.0), (False, False))
        self.assertIsNone(self.strategy._buy_stop)
        self.assertIsNone(self.strategy._sell_stop)


if __name__ == "__main__":
    unittest.main()
