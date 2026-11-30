import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.linreg_channel_band_limit import LinregChannelBandLimit, LinregChannelBandLimitConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    hi = Price.from_str(f"{close + 2.0:.2f}")
    lo = Price.from_str(f"{close - 2.0:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=hi,
        low=lo,
        close=px,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LinregChannelBandLimitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LinregChannelBandLimit(config)
        self.assertEqual(strategy.config.length, 100)
        explicit_zero = LinregChannelBandLimitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            offset=0,
        )
        self.assertEqual(explicit_zero.offset, 0)

    def test_advance_warmup_path(self):
        config = LinregChannelBandLimitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LinregChannelBandLimit(config)
        for i in range(1, 101):
            strategy._advance(_bar(100.0 + (i % 5), i), trade=False)
        result = strategy._advance(_bar(105.0, 101), trade=True)
        self.assertIsNotNone(result)
        self.assertGreater(result["mid"], 0.0)


if __name__ == "__main__":
    unittest.main()
