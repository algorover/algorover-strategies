import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_buy_dip_i0dyr import BuyDipI0dyrConfig, BuyDipI0dyr


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BuyDipI0dyrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BuyDipI0dyr(config)



if __name__ == "__main__":
    unittest.main()
