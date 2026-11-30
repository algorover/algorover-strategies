import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.iir_alma_squeeze_cross_long import IirAlmaSqueezeCrossLong, IirAlmaSqueezeCrossLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = IirAlmaSqueezeCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = IirAlmaSqueezeCrossLong(config)
        self.assertEqual(strategy.config.iir_x_length, 555)

    def test_advance_synthetic_bars(self) -> None:
        config = IirAlmaSqueezeCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            ma_resolution=1,
            ma_length_1=3,
            ma_length_2=5,
            ma_length_3=8,
            iir_resolution=1,
            iir_length_1=5,
            iir_length_2=8,
            iir_length_3=13,
            iir_x_length=10,
            iir_x_resolution=1,
            iir_x2_length=5,
            iir_x2_resolution=1,
            alma_period=5,
            alma_sigma=2.0,
        )
        strategy = IirAlmaSqueezeCrossLong(config)
        bar_type = config.bar_type
        for i in range(120):
            px = 50000.0 + (i % 11) * 25.0 - (i % 7) * 15.0
            strategy._advance(px, trade=False)


if __name__ == "__main__":
    unittest.main()
