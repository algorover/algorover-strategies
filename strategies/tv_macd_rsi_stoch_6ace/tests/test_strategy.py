import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_rsi_stoch_6ace import MacdRsiStoch6aceConfig, MacdRsiStoch6ace


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdRsiStoch6aceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MacdRsiStoch6ace(config)



if __name__ == "__main__":
    unittest.main()
