import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_bb_rsi_long_close import MacdBbRsiLongClose, MacdBbRsiLongCloseConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, step: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MacdBbRsiLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            macd_fast_length=3,
            macd_slow_length=5,
            bb_length=5,
            rsi_length=5,
        )
        strategy = MacdBbRsiLongClose(config)
        self.assertEqual(strategy.config.bb_length, 5)

    def test_advance_warmup_path(self):
        config = MacdBbRsiLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            macd_fast_length=3,
            macd_slow_length=5,
            macd_signal_length=3,
            bb_length=5,
            rsi_length=5,
            warmup_days=5,
        )
        strategy = MacdBbRsiLongClose(config)
        price = 100.0
        for step in range(30):
            price += 0.2 if step % 2 == 0 else -0.1
            strategy._advance(price, trade=False)
        result = strategy._advance(price, trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("buy", result)
        self.assertIn("sell", result)


if __name__ == "__main__":
    unittest.main()
