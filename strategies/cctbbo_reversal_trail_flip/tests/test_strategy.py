import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.cctbbo_reversal_trail_flip import CctbboReversalTrailFlip, CctbboReversalTrailFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, high: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    hi = high if high is not None else close + 5.0
    lo = close - 5.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CctbboReversalTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = CctbboReversalTrailFlip(config)
        self.assertEqual(strategy.config.stddev_length, 20)

    def test_advance_warmup_path(self):
        config = CctbboReversalTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = CctbboReversalTrailFlip(config)
        for index in range(1, 30):
            strategy._advance(_make_bar(50000.0 + index * 10.0, index=index), trade=False)
        result = strategy._advance(_make_bar(50300.0, index=30), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
