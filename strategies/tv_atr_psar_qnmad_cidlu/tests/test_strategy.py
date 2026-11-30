import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_atr_psar_qnmad_cidlu.strategy import TvAtrPsarQnmadCidluConfig

class T(unittest.TestCase):
    def test_cfg(self):
        c = TvAtrPsarQnmadCidluConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.entry_bars, 1)
