import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_open_close_cross_flip import (
    HtfOpenCloseCrossFlip,
    HtfOpenCloseCrossFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")


def _bar(open_px: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HtfOpenCloseCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HtfOpenCloseCrossFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_synthetic_bars(self) -> None:
        config = HtfOpenCloseCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HtfOpenCloseCrossFlip(config)
        for i in range(25):
            strategy._advance(_bar(100.0, 99.0, i), trade=False)
        long_sig, short_sig = strategy._advance(_bar(99.0, 101.0, 26), trade=True)
        self.assertTrue(long_sig)
        self.assertFalse(short_sig)


if __name__ == "__main__":
    unittest.main()
