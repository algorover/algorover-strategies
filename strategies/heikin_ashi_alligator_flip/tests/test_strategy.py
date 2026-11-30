import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.heikin_ashi_alligator_flip import HeikinAshiAlligatorFlip, HeikinAshiAlligatorFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(open_: float, high: float, low: float, close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HeikinAshiAlligatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikinAshiAlligatorFlip(config)
        self.assertEqual(strategy.config.jaw_length, 1248)

    def test_advance_warmup_path(self):
        config = HeikinAshiAlligatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikinAshiAlligatorFlip(config)
        need = max(config.jaw_length, config.teeth_length, config.lips_length) + 5
        for index in range(1, need):
            close = 100.0 + index * 0.01
            strategy._advance(
                _make_bar(close - 0.2, close + 1, close - 1, close, index=index),
                trade=False,
            )
        result = strategy._advance(_make_bar(110, 112, 108, 111, index=need), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
