import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_linreg_pearson_qwwtv import LinregPearsonQwwtvConfig, LinregPearsonQwwtv


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = LinregPearsonQwwtvConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        LinregPearsonQwwtv(config)



if __name__ == "__main__":
    unittest.main()
