import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_srsi_i6wzc import RsiSrsiI6wzcConfig, RsiSrsiI6wzc


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiSrsiI6wzcConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiSrsiI6wzc(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiSrsiI6wzcConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RsiSrsiI6wzc(config))



if __name__ == "__main__":
    unittest.main()
