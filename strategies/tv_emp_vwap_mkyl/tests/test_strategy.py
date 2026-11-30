import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_emp_vwap_mkyl.strategy import TvEmpVwapMkylConfig

class T(unittest.TestCase):
    def test_defaults(self):
        c = TvEmpVwapMkylConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'), bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
        self.assertEqual(str(c.instrument_id), 'BTCUSDT-PERP.BINANCE')

if __name__ == '__main__':
    unittest.main()
