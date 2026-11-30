import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_momentum_rsi_ema_reversal_flip import (
    CciMomentumRsiEmaReversalFlip,
    CciMomentumRsiEmaReversalFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CciMomentumRsiEmaReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(CciMomentumRsiEmaReversalFlip(config).config.cci_momentum_length, 10)

    def test_advance_warmup(self):
        strategy = CciMomentumRsiEmaReversalFlip(
            CciMomentumRsiEmaReversalFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                ema_filter_length=20,
            )
        )
        price = 50000.0
        for i in range(1, 45):
            result = strategy._advance(_bar(price + (i % 5), i), trade=False)
            if i >= 34:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
