import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_ppo_divergence_3140.signal_engine import PpoDivergenceEngine
from strategies.tv_ppo_divergence_3140.strategy import TvPpoDivergence3140Config
class T(unittest.TestCase):
    def test_engine_warmup(self):
        e=PpoDivergenceEngine()
        out=None
        for i in range(40):
            out=e.update(100+i,101+i,99+i)
        self.assertIsNotNone(out)
    def test_cfg(self):
        self.assertTrue(TvPpoDivergence3140Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL')).long_term_div)
