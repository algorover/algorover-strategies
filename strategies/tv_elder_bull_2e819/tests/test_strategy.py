import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_elder_bull_2e819 import ElderBull2e819Config, ElderBull2e819


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ElderBull2e819Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ElderBull2e819(config)



if __name__ == "__main__":
    unittest.main()
