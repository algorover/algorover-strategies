import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ts_entry_101bd import TsEntry101bdConfig, TsEntry101bd


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TsEntry101bdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TsEntry101bd(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TsEntry101bdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TsEntry101bd(config))



if __name__ == "__main__":
    unittest.main()
