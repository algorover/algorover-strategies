import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_oversold_pyramid_long import RsiOversoldPyramidLong, RsiOversoldPyramidLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RsiOversoldPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(getattr(RsiOversoldPyramidLong(config).config, "rsi_entry"), 20.0)

    def test_advance_path(self):
        strategy = RsiOversoldPyramidLong(
            RsiOversoldPyramidLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                warmup_days=5,
            )
        )
        bar_type = strategy.config.bar_type
        price = 50000.0
        for i in range(30):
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
            if hasattr(strategy, "_advance"):
                result = strategy._advance(bar, trade=True)
            else:
                strategy.on_bar(bar)
                result = True
            if result is not None:
                pass


if __name__ == "__main__":
    unittest.main()
