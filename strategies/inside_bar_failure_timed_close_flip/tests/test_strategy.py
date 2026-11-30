import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.inside_bar_failure_timed_close_flip import InsideBarFailureTimedCloseFlip
from strategies.inside_bar_failure_timed_close_flip import InsideBarFailureTimedCloseFlipConfig
from strategies.inside_bar_failure_timed_close_flip.strategy import Candle
from strategies.inside_bar_failure_timed_close_flip.strategy import inside_bar_failure_signals

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL")


def _bar(high: float, low: float, close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 259_200_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = InsideBarFailureTimedCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = InsideBarFailureTimedCloseFlip(config)
        self.assertEqual(strategy.config.look_forward_bars, 3)

    def test_inside_bar_failure_helper(self):
        mother = Candle(high=110.0, low=90.0, close=100.0)
        inside = Candle(high=105.0, low=95.0, close=100.0)
        current = Candle(high=104.0, low=94.0, close=96.0)
        long_signal, short_signal = inside_bar_failure_signals(mother, inside, current)
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

    def test_advance_warmup_path(self):
        config = InsideBarFailureTimedCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = InsideBarFailureTimedCloseFlip(config)
        bars = [
            _bar(110.0, 90.0, 100.0, 0),
            _bar(105.0, 95.0, 100.0, 1),
            _bar(104.0, 94.0, 96.0, 2),
            _bar(103.0, 95.5, 98.0, 3),
        ]
        for bar in bars:
            strategy._advance(bar, trade=False)
        result = strategy._advance(bars[-1], trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
