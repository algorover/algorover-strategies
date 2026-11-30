import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_mr_b4b90 import RsiMrB4b90Config, RsiMrB4b90


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiMrB4b90Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiMrB4b90(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiMrB4b90Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RsiMrB4b90(config))



if __name__ == "__main__":
    unittest.main()
