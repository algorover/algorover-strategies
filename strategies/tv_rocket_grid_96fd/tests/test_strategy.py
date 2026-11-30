import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_rocket_grid_96fd.strategy import TvRocketGrid96fdConfig

class T(unittest.TestCase):
    def test_defaults(self):
        c = TvRocketGrid96fdConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(str(c.instrument_id), 'BTCUSDT-PERP.BINANCE')

if __name__ == '__main__':
    unittest.main()
