import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_sma_cross_tgbvg.strategy import TvSmaCrossTgbvgConfig

class T(unittest.TestCase):
    def test_defaults(self):
        c = TvSmaCrossTgbvgConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(c.ma_fast, 8)

if __name__ == '__main__':
    unittest.main()
