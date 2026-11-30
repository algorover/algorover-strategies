import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_gold_scalp_4af0b import GoldScalp4af0bConfig, GoldScalp4af0b


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = GoldScalp4af0bConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        GoldScalp4af0b(config)



if __name__ == "__main__":
    unittest.main()
