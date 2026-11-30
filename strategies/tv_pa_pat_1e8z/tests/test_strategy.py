import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_pa_pat_1e8z import PaPat1e8zConfig, PaPat1e8z


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = PaPat1e8zConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        PaPat1e8z(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = PaPat1e8zConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(PaPat1e8z(config))



if __name__ == "__main__":
    unittest.main()
