import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_atr_trail_2179.strategy import TvAtrTrail2179Config, _Trail
class T(unittest.TestCase):
    def test_defaults(self):
        TvAtrTrail2179Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
    def test_trail(self):
        t=_Trail(5,3.5)
        for h,l,c in [(11,9,10),(12,10,11),(13,11,12),(14,12,13),(15,13,14),(16,14,15)]:
            t.upd(h,l,c)
        self.assertIsNotNone(t.v)
