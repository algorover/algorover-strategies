import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_momentum_cross_persist import (
    EmaRsiMomentumCrossPersist,
    EmaRsiMomentumCrossPersistConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaRsiMomentumCrossPersistConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMomentumCrossPersist(config)
        self.assertEqual(getattr(strategy.config, "ema_trend_length"), 55)

    def test_advance_synthetic_bars(self):
        config = EmaRsiMomentumCrossPersistConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMomentumCrossPersist(config)
        for i in range(80):
            strategy._advance(_bar(50000.0 + i * 100.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
