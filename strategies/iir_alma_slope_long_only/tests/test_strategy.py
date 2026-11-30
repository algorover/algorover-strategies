import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.iir_alma_slope_long_only import IirAlmaSlopeLongOnly, IirAlmaSlopeLongOnlyConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = IirAlmaSlopeLongOnlyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            iir_x_length=3,
            iir_x_resolution_minutes=5,
            iir_x2_length=5,
            iir_x2_resolution_minutes=5,
            alma_period=5,
            warmup_days=1,
        )
        strategy = IirAlmaSlopeLongOnly(config)
        close = 50000.0
        for index in range(40):
            close += 25.0 if index % 2 else -10.0
            strategy._advance(close, trade=False)
        self.assertEqual(config.chart_minutes, 5)


if __name__ == "__main__":
    unittest.main()
