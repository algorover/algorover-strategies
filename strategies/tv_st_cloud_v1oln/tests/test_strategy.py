import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_st_cloud_v1oln import StCloudV1olnConfig, StCloudV1oln


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = StCloudV1olnConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        StCloudV1oln(config)



if __name__ == "__main__":
    unittest.main()
