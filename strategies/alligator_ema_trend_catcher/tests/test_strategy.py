import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.alligator_ema_trend_catcher import (
    AlligatorEmaTrendCatcher,
    AlligatorEmaTrendCatcherConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 300_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AlligatorEmaTrendCatcherConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = AlligatorEmaTrendCatcher(config)
        self.assertEqual(strategy.config.trendline_length, 200)

    def test_advance_detects_bullish_alignment(self):
        config = AlligatorEmaTrendCatcherConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            trendline_length=20,
        )
        strategy = AlligatorEmaTrendCatcher(config)
        closes = [100.0 + i * 0.3 for i in range(250)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(_make_bar(close, index=index), trade=False)
        state = strategy._advance(_make_bar(175.0, index=len(closes) + 1), trade=True)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state["enter_long"])


if __name__ == "__main__":
    unittest.main()
