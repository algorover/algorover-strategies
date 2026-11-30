import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_bb_breakout_cab9.strategy import TvBbBreakoutCab9Config
class T(unittest.TestCase):
    def test_len(self):
        self.assertEqual(TvBbBreakoutCab9Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL')).bb_length,15)
