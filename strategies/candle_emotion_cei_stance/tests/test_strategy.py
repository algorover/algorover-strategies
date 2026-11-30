import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candle_emotion_cei_stance import (
    CandleEmotionCeiStance,
    CandleEmotionCeiStanceConfig,
)


def _bar(close: float, ts: int, *, spread: float = 50.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    o = close - spread * 0.2
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CandleEmotionCeiStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CandleEmotionCeiStance(config)
        self.assertEqual(strategy.config.lookback_period, 14)

    def test_advance_synthetic_bars(self):
        config = CandleEmotionCeiStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CandleEmotionCeiStance(config)
        price = 50000.0
        for i in range(25):
            price += (i % 4 - 2) * 200.0
            strategy._advance(_bar(price, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
