import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_kama_umj3c96 import KamaUmj3c96Config, KamaUmj3c96


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = KamaUmj3c96Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        KamaUmj3c96(config)



if __name__ == "__main__":
    unittest.main()
