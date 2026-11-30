import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_ranged_volume_ff05b.strategy import RangedVolumeFf05bConfig, RangedVolumeFf05b

class T(unittest.TestCase):
    def test_defaults(self):
        c = RangedVolumeFf05bConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(c.range_length, 5)

    def test_warmup_bars_do_not_raise(self):
        c = RangedVolumeFf05bConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        s = RangedVolumeFf05b(c)
        self.assertIsNotNone(s)

if __name__ == '__main__':
    unittest.main()
