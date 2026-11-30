import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fast_rsi_body_filter_flip import FastRsiBodyFilterFlip, FastRsiBodyFilterFlipConfig


def _bar(close: float, ts: int, *, open_px: float | None = None) -> Bar:
    open_px = close - 2.0 if open_px is None else open_px
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FastRsiBodyFilterFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = FastRsiBodyFilterFlip(config)
        self.assertEqual(strategy.config.rsi_period, 7)

    def test_advance_synthetic_bars(self):
        config = FastRsiBodyFilterFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = FastRsiBodyFilterFlip(config)
        price = 100.0
        sig = None
        for i in range(25):
            price -= 0.5
            sig = strategy._advance(_bar(price, i + 1, open_px=price + 3.0))
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertIn("rsi", sig)


if __name__ == "__main__":
    unittest.main()
