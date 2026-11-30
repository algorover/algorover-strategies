import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_qullam_v2_a6478 import QullamV2A6478Config, QullamV2A6478


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = QullamV2A6478Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        QullamV2A6478(config)



if __name__ == "__main__":
    unittest.main()
