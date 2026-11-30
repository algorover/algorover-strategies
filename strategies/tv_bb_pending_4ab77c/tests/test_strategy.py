import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_bb_pending_4ab77c import BbPending4ab77cConfig, BbPending4ab77c


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BbPending4ab77cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BbPending4ab77c(config)



if __name__ == "__main__":
    unittest.main()
