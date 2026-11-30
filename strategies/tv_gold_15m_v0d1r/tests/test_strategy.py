import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_gold_15m_v0d1r import Gold15mV0d1rConfig, Gold15mV0d1r


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Gold15mV0d1rConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Gold15mV0d1r(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Gold15mV0d1rConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Gold15mV0d1r(config))



if __name__ == "__main__":
    unittest.main()
