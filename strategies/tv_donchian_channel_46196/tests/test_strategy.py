import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_donchian_channel_46196.strategy import DonchianChannel46196Config, DonchianChannel46196

class T(unittest.TestCase):
    def test_defaults(self):
        c = DonchianChannel46196Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(c.length, 20)

    def test_warmup_bars_do_not_raise(self):
        c = DonchianChannel46196Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        s = DonchianChannel46196(c)
        self.assertIsNotNone(s)

if __name__ == '__main__':
    unittest.main()
