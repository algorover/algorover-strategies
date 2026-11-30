import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.inertia_rvi_ema_stance_flip import (
    InertiaRviEmaStanceFlip,
    InertiaRviEmaStanceFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = InertiaRviEmaStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = InertiaRviEmaStanceFlip(config)
        self.assertEqual(strategy.config.period, 10)
        self.assertEqual(strategy.config.smooth, 14)
        self.assertFalse(strategy.config.reverse)

    def test_advance_synthetic_bars(self) -> None:
        config = InertiaRviEmaStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = InertiaRviEmaStanceFlip(config)
        for i in range(40):
            strategy._advance(_bar(100.0 + (i % 5) * 0.4, i), trade=False)
        self.assertTrue(strategy._rvi_ema.initialized)


if __name__ == "__main__":
    unittest.main()
