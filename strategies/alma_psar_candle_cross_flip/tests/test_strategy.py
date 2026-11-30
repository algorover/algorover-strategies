import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.alma_psar_candle_cross_flip import (
    AlmaPsarCandleCrossFlip,
    AlmaPsarCandleCrossFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, step: int, *, bullish: bool = True) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 3_600_000_000_000
    if bullish:
        open_px = close - 10.0
    else:
        open_px = close + 10.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AlmaPsarCandleCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = AlmaPsarCandleCrossFlip(config)
        self.assertEqual(strategy.config.alma_length, 50)

    def test_advance_warmup_path(self):
        config = AlmaPsarCandleCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            alma_length=5,
        )
        strategy = AlmaPsarCandleCrossFlip(config)
        price = 1000.0
        for step in range(12):
            price += 5.0
            strategy._advance(_bar(price, step), trade=False)
        result = strategy._advance(_bar(price + 5.0, 12), trade=True)
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
