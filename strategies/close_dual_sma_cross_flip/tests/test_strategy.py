import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_dual_sma_cross_flip import CloseDualSmaCrossFlip, CloseDualSmaCrossFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 100:.1f}"),
        high=Price.from_str(f"{close + 200:.1f}"),
        low=Price.from_str(f"{close - 200:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(150),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseDualSmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        CloseDualSmaCrossFlip(config)

    def test_indicator_path_warms(self):
        config = CloseDualSmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CloseDualSmaCrossFlip(config)
        for i in range(55):
            c = 50000.0 + math.sin(i / 4.0) * 800.0
            strategy._advance(_bar(c, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
