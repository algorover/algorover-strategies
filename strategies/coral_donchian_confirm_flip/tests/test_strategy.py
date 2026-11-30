import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.coral_donchian_confirm_flip import (
    CoralDonchianConfirmFlip,
    CoralDonchianConfirmFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    spread = close * 0.02
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CoralDonchianConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = CoralDonchianConfirmFlip(config)
        self.assertEqual(strategy.config.donchian_length, 20)

    def test_advance_numeric_path(self) -> None:
        strategy = CoralDonchianConfirmFlip(
            CoralDonchianConfirmFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            )
        )
        price = 50000.0
        for index in range(1, 30):
            buy_sig, sell_sig = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertFalse(buy_sig)
            self.assertFalse(sell_sig)
            price += 500.0
        buy_sig, sell_sig = strategy._advance(_make_bar(price, index=30), trade=True)
        self.assertIsInstance(buy_sig, bool)
        self.assertIsInstance(sell_sig, bool)


if __name__ == "__main__":
    unittest.main()
