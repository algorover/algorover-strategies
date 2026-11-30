import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_single_ema_cross_2004.strategy import TvSingleEmaCross2004, TvSingleEmaCross2004Config
class EmaCrossTest(unittest.TestCase):
 def test_config(self):
  c=TvSingleEmaCross2004Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
  self.assertGreater(c.fast_ema_period,0); self.assertGreater(c.slow_ema_buy_period,c.fast_ema_period)
