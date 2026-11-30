import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.engulf_pattern_rr_bracket_flip import EngulfPatternRrBracketFlip, EngulfPatternRrBracketFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(
    open_: float,
    high: float,
    low: float,
    close: float,
    index: int,
) -> Bar:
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
        config = EngulfPatternRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EngulfPatternRrBracketFlip(config)
        self.assertEqual(strategy.config.risk_reward, 1.5)

    def test_advance_warmup_path(self):
        config = EngulfPatternRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EngulfPatternRrBracketFlip(config)
        bars = [
            _bar(102, 103, 100, 101, 1),
            _bar(101, 102, 99, 100, 2),
            _bar(100, 105, 99, 104, 3),
        ]
        for bar in bars[:-1]:
            strategy._advance(bar, trade=False)
        long_sig, short_sig = strategy._advance(bars[-1], trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
