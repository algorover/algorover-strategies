import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.linreg_cog_percent_channel_flip import LinregCogPercentChannelFlip
from strategies.linreg_cog_percent_channel_flip import LinregCogPercentChannelFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 2.0:.2f}"),
        low=Price.from_str(f"{close - 2.0:.2f}"),
        close=px,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LinregCogPercentChannelFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LinregCogPercentChannelFlip(config)
        self.assertEqual(strategy.config.length, 20)

    def test_advance_warmup_path(self):
        config = LinregCogPercentChannelFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LinregCogPercentChannelFlip(config)
        for i in range(1, 21):
            strategy._advance(_bar(100.0 + i * 0.2, i), trade=False)
        possig = strategy._advance(_bar(110.0, 21), trade=True)
        self.assertIn(possig, (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
