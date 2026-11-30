import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_vwma_sma_eb55d import VwmaSmaEb55dConfig, VwmaSmaEb55d


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = VwmaSmaEb55dConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.tp_mult, 1.0)
        VwmaSmaEb55d(c)



if __name__ == "__main__":
    unittest.main()
