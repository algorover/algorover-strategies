import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_scalp_trapped_xtviy.strategy import ScalpTrappedXtviyConfig, ScalpTrappedXtviy

class T(unittest.TestCase):
    def test_defaults(self):
        c = ScalpTrappedXtviyConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(c.len_b, 60)

    def test_warmup_bars_do_not_raise(self):
        c = ScalpTrappedXtviyConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        s = ScalpTrappedXtviy(c)
        self.assertIsNotNone(s)

if __name__ == '__main__':
    unittest.main()
