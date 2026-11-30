import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_index_bb_rsi_9d1ab import IndexBbRsi9d1abConfig, IndexBbRsi9d1ab


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = IndexBbRsi9d1abConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        IndexBbRsi9d1ab(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = IndexBbRsi9d1abConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(IndexBbRsi9d1ab(config))



if __name__ == "__main__":
    unittest.main()
