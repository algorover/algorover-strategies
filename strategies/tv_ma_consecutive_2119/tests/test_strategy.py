import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ma_consecutive_2119 import TvMaConsecutive2119, TvMaConsecutive2119Config
from strategies.tv_ma_consecutive_2119.strategy import ma_pair


class PackageTests(unittest.TestCase):
    def test_defaults(self) -> None:
        config = TvMaConsecutive2119Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        self.assertEqual(config.consecutive_bars, 4)
        TvMaConsecutive2119(config)

    def test_ma_pair_ema_length_one(self) -> None:
        current, last = ma_pair(101.0, 100.0, select_ma=2, length=1, prev_current=100.0)
        self.assertEqual(current, 101.0)
        self.assertEqual(last, 100.0)


if __name__ == "__main__":
    unittest.main()
