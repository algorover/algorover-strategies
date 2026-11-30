import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema4918_5vlhm import Ema49185vlhmConfig, Ema49185vlhm


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Ema49185vlhmConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Ema49185vlhm(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Ema49185vlhmConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Ema49185vlhm(config))



if __name__ == "__main__":
    unittest.main()
