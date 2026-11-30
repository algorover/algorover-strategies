import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_sar_trend_flip import AdxSarTrendFlip, AdxSarTrendFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AdxSarTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(AdxSarTrendFlip(config).config.adx_threshold, 25.0)

    def test_advance_path(self):
        strategy = AdxSarTrendFlip(
            AdxSarTrendFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                adx_length=5,
                adx_smoothing=5,
            )
        )
        bar_type = strategy.config.bar_type
        price = 50000.0
        for i in range(40):
            drift = (i % 7) - 3
            close = price + drift * 120.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 200:.2f}"),
                low=Price.from_str(f"{close - 200:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=True)
            if result is not None:
                self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
