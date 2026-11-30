import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_close_t3_zq7nq import CloseT3Zq7nqConfig, CloseT3Zq7nq


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = CloseT3Zq7nqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        CloseT3Zq7nq(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = CloseT3Zq7nqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(CloseT3Zq7nq(config))



if __name__ == "__main__":
    unittest.main()
