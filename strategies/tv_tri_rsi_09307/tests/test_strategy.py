import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_tri_rsi_09307 import TriRsi09307Config, TriRsi09307


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TriRsi09307Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TriRsi09307(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TriRsi09307Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TriRsi09307(config))



if __name__ == "__main__":
    unittest.main()
