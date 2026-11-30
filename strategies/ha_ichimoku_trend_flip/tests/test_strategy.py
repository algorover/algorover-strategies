import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ha_ichimoku_trend_flip import HaIchimokuTrendFlip
from strategies.ha_ichimoku_trend_flip import HaIchimokuTrendFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 80:.2f}"),
        low=Price.from_str(f"{close - 80:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HaIchimokuTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaIchimokuTrendFlip(config)
        self.assertEqual(strategy.config.displacement, 24)

    def test_advance_synthetic_bars(self):
        config = HaIchimokuTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaIchimokuTrendFlip(config)
        price = 50000.0
        for i in range(120):
            price += 100.0 if i % 5 < 3 else -50.0
            strategy._advance(_bar(price, i + 1), trade=False)
        result = strategy._advance(_bar(price, 121), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("long_entry", result)


if __name__ == "__main__":
    unittest.main()
