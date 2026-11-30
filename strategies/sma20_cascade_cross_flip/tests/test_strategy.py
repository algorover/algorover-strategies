import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma20_cascade_cross_flip import Sma20CascadeCrossFlip, Sma20CascadeCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma20CascadeCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma4_length, 200)

    def test_advance_synthetic_bars(self) -> None:
        strategy = Sma20CascadeCrossFlip(
            Sma20CascadeCrossFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                ma1_length=3,
                ma2_length=5,
                ma3_length=8,
                ma4_length=12,
            )
        )
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        price = 50000.0
        for index in range(25):
            price += 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.1f}"),
                high=Price.from_str(f"{price + 5:.1f}"),
                low=Price.from_str(f"{price - 5:.1f}"),
                close=Price.from_str(f"{price:.1f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=(index + 1) * 3_600_000_000_000,
                ts_init=(index + 1) * 3_600_000_000_000,
            )
            strategy._advance(bar, trade=index >= 12)


if __name__ == "__main__":
    unittest.main()
