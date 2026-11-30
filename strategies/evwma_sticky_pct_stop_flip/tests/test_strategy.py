import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.evwma_sticky_pct_stop_flip import (
    EvwmaStickyPctStopFlip,
    EvwmaStickyPctStopFlipConfig,
)


def _bar(close: float, volume: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EvwmaStickyPctStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EvwmaStickyPctStopFlip(config)
        self.assertEqual(strategy.config.fast_sum_length, 5)

    def test_advance_synthetic_bars(self):
        config = EvwmaStickyPctStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EvwmaStickyPctStopFlip(config)
        price = 50000.0
        for i in range(30):
            price += (i % 5 - 2) * 100.0
            strategy._advance(_bar(price, 200.0 + i * 10, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
