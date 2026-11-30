import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ha_zscore_percentile_ema_flip import (
    HaZscorePercentileEmaFlip,
    HaZscorePercentileEmaFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 300_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HaZscorePercentileEmaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(HaZscorePercentileEmaFlip(config).config.zscore_length, 25)

    def test_advance_smoke(self) -> None:
        config = HaZscorePercentileEmaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ha_ema_length=5,
            zscore_length=8,
            ema_score_length=5,
            percentile_length=10,
            highest_length=12,
            warmup_days=30,
        )
        strategy = HaZscorePercentileEmaFlip(config)
        bar_count = min(3000, config.warmup_days * 288)
        for i in range(bar_count):
            strategy._advance(_bar(50_000.0 + i * 0.5, i), trade=False)


if __name__ == "__main__":
    unittest.main()
