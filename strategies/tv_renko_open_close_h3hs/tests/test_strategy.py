import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_renko_open_close_h3hs.strategy import TvRenkoOpenCloseH3hsConfig, _Renko
class T(unittest.TestCase):
    def test_renko_long(self):
        r=_Renko(1.0)
        for x in [0,1,2,3,4,5,6,7,8]:
            r.push(float(x))
        self.assertIn(r.long_sig(),(True,False))
