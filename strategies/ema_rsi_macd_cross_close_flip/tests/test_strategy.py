import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_macd_cross_close_flip import (
    EmaRsiMacdCrossCloseFlip,
    EmaRsiMacdCrossCloseFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(200),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaRsiMacdCrossCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMacdCrossCloseFlip(config)
        self.assertEqual(strategy.config.fast_ma_length, 9)

    def test_advance_synthetic_bars(self):
        config = EmaRsiMacdCrossCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMacdCrossCloseFlip(config)
        for i in range(80):
            strategy._advance(_bar(50000.0 + i * 20.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
