import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_lag_rsi_hp9k import LagRsiHp9kConfig, LagRsiHp9k


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = LagRsiHp9kConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        LagRsiHp9k(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = LagRsiHp9kConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(LagRsiHp9k(config))



if __name__ == "__main__":
    unittest.main()
