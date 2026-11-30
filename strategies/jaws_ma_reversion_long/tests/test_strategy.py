import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.jaws_ma_reversion_long import JawsMaReversionLong, JawsMaReversionLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = JawsMaReversionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = JawsMaReversionLong(config)
        self.assertEqual(strategy.config.big_length, 5)

    def test_advance_synthetic_bars(self) -> None:
        config = JawsMaReversionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            small_length=2,
            big_length=4,
        )
        strategy = JawsMaReversionLong(config)
        price = 50000.0
        for index in range(20):
            price += 300.0 if index % 2 == 0 else -400.0
            strategy._advance(price, trade=False)


if __name__ == "__main__":
    unittest.main()
