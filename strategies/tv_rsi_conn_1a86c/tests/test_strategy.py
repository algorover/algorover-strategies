import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_conn_1a86c import RsiConn1a86cConfig, RsiConn1a86c


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiConn1a86cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiConn1a86c(config)



if __name__ == "__main__":
    unittest.main()
