import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_turtle_channel_ltmvj.strategy import TvTurtleChannelLtmvjConfig

class T(unittest.TestCase):
    def test_cfg(self):
        c = TvTurtleChannelLtmvjConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.enter_period, 20)
