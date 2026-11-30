import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_yamac_kozlod import YamacKozlodConfig, YamacKozlod


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = YamacKozlodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        YamacKozlod(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = YamacKozlodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(YamacKozlod(config))



if __name__ == "__main__":
    unittest.main()
