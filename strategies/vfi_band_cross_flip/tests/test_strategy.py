import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vfi_band_cross_flip import VfiBandCrossFlip, VfiBandCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VfiBandCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            vfi_length=20,
            inter_stdev_length=10,
            band_stdev_length=10,
            warmup_days=30,
        )
        strategy = VfiBandCrossFlip(config)
        self.assertEqual(strategy.config.signal_length, 15)

    def test_advance_smoke(self):
        config = VfiBandCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            vfi_length=10,
            signal_length=3,
            smooth_length=3,
            inter_stdev_length=5,
            band_stdev_length=5,
            warmup_days=10,
        )
        strategy = VfiBandCrossFlip(config)
        bar_type = config.bar_type
        for i in range(25):
            px = 50000.0 + i
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.1f}"),
                high=Price.from_str(f"{px + 30:.1f}"),
                low=Price.from_str(f"{px - 30:.1f}"),
                close=Price.from_str(f"{px + 1:.1f}"),
                volume=Quantity.from_str("200"),
                ts_event=i * 3_600_000_000_000,
                ts_init=i * 3_600_000_000_000,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
