import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_ha_faq_au0jg.strategy import TvHaFaqAu0jgConfig

class T(unittest.TestCase):
    def test_cfg(self):
        c = TvHaFaqAu0jgConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.fast_length, 5)
