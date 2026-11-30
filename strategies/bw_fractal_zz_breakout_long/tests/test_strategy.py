import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bw_fractal_zz_breakout_long import BwFractalZzBreakoutLong, BwFractalZzBreakoutLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(high: float, low: float, close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 0.5:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BwFractalZzBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = BwFractalZzBreakoutLong(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_warmup_path(self):
        config = BwFractalZzBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = BwFractalZzBreakoutLong(config)
        for index in range(1, 12):
            base = 100.0 + index
            strategy._advance(
                _make_bar(base + 1, base - 1, base, index=index),
                trade=False,
            )
        entry, exit_ = strategy._advance(_make_bar(115, 110, 112, index=12), trade=True)
        self.assertIsInstance(entry, bool)
        self.assertIsInstance(exit_, bool)


if __name__ == "__main__":
    unittest.main()
