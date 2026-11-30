import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dema_envelope_limit_revert_long import (
    DemaEnvelopeLimitRevertLong,
    DemaEnvelopeLimitRevertLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DemaEnvelopeLimitRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DemaEnvelopeLimitRevertLong(config)
        self.assertEqual(strategy.config.ma_window, 5)
        self.assertEqual(strategy.config.envelope_count, 5)
        self.assertTrue(strategy.config.use_longs)
        self.assertFalse(strategy.config.use_shorts)

    def test_advance_synthetic_bars(self) -> None:
        config = DemaEnvelopeLimitRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DemaEnvelopeLimitRevertLong(config)
        last = None
        for i in range(20):
            last = strategy._advance(_bar(100.0 + i * 0.2, i), trade=True)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
