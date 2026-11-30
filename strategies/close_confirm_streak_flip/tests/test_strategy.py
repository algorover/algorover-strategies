import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_confirm_streak_flip import CloseConfirmStreakFlip, CloseConfirmStreakFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
    spread = close * 0.001
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - spread:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CloseConfirmStreakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = CloseConfirmStreakFlip(config)
        self.assertEqual(strategy.config.confirm_bars, 1)

    def test_advance_warmup_path(self) -> None:
        config = CloseConfirmStreakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            confirm_bars=1,
        )
        strategy = CloseConfirmStreakFlip(config)
        price = 90000.0
        long_sig, short_sig = strategy._advance(price, trade=False)
        self.assertFalse(long_sig)
        self.assertFalse(short_sig)
        long_sig, short_sig = strategy._advance(price + 500.0, trade=True)
        self.assertTrue(long_sig)
        self.assertFalse(short_sig)


if __name__ == "__main__":
    unittest.main()
