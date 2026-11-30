import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_vol_ema_momentum_flip import (
    MacdVolEmaMomentumFlip,
    MacdVolEmaMomentumFlipConfig,
)


def _bar(close: float, ts: int, vol: int = 100) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 3:.2f}"),
        low=Price.from_str(f"{close - 3:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(vol),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdVolEmaMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdVolEmaMomentumFlip(config)
        self.assertEqual(strategy.config.fast_length, 9)

    def test_advance_synthetic_bars(self) -> None:
        config = MacdVolEmaMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdVolEmaMomentumFlip(config)
        price = 2500.0
        for i in range(40):
            price += 5.0 if i % 3 else -2.0
            strategy._advance(_bar(price, i, vol=120 + i), trade=False)

    def test_ema_cross_before_volume_window_full(self) -> None:
        config = MacdVolEmaMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            volume_strength_length=20,
        )
        strategy = MacdVolEmaMomentumFlip(config)
        price = 2500.0
        for i in range(35):
            price += 8.0
            result = strategy._advance(_bar(price, i, vol=100), trade=True)
            if i == 34:
                self.assertIsNotNone(result)
                buy_sig, sell_sig = result
                self.assertIsInstance(buy_sig, bool)
                self.assertIsInstance(sell_sig, bool)


if __name__ == "__main__":
    unittest.main()
