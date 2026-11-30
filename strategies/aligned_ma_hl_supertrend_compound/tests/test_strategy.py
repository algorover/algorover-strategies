import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.aligned_ma_hl_supertrend_compound import (
    AlignedMaHlSupertrendCompound,
    AlignedMaHlSupertrendCompoundConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AlignedMaHlSupertrendCompoundConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AlignedMaHlSupertrendCompound(config)
        self.assertEqual(strategy.config.supertrend_mult, 3.0)

    def test_advance_synthetic_bars(self) -> None:
        config = AlignedMaHlSupertrendCompoundConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AlignedMaHlSupertrendCompound(config)
        for i in range(250):
            strategy._advance(_bar(100.0 + i * 0.1, i), trade=False)


if __name__ == "__main__":
    unittest.main()
