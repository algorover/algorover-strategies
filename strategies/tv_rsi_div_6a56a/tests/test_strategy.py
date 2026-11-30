import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_div_6a56a import RsiDiv6a56aConfig, RsiDiv6a56a


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiDiv6a56aConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiDiv6a56a(config)



if __name__ == "__main__":
    unittest.main()
