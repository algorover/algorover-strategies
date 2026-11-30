import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ma_swing_6d7de import MaSwing6d7deConfig, MaSwing6d7de


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MaSwing6d7deConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MaSwing6d7de(config)



if __name__ == "__main__":
    unittest.main()
