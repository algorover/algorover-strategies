import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fisher_stoch_trail_flip import FisherStochTrailFlip, FisherStochTrailFlipConfig


def _day_bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 20:.1f}"),
        high=Price.from_str(f"{close + 300:.1f}"),
        low=Price.from_str(f"{close - 300:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(5000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FisherStochTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        FisherStochTrailFlip(config)

    def test_indicator_path_warms(self):
        config = FisherStochTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FisherStochTrailFlip(config)
        state = None
        for i in range(50):
            c = 50000.0 + math.sin(i / 4.0) * 2500.0
            state = strategy._advance(_day_bar(c, i + 1))
        self.assertIsNotNone(state)


if __name__ == "__main__":
    unittest.main()
