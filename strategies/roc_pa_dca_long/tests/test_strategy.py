import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.roc_pa_dca_long import RocPaDcaLong, RocPaDcaLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RocPaDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertIsNotNone(RocPaDcaLong(config))


if __name__ == "__main__":
    unittest.main()
