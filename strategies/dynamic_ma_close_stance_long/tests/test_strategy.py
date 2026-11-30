import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dynamic_ma_close_stance_long import (
    DynamicMaCloseStanceLong,
    DynamicMaCloseStanceLongConfig,
)


def _bar(close: float, ts: int, *, spread: float = 2.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DynamicMaCloseStanceLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DynamicMaCloseStanceLong(config)
        self.assertEqual(strategy.config.ma_period, 7)

    def test_advance_synthetic_bars(self) -> None:
        config = DynamicMaCloseStanceLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DynamicMaCloseStanceLong(config)
        for i in range(15):
            strategy._advance(_bar(100.0 + i, i), trade=False)


if __name__ == "__main__":
    unittest.main()
