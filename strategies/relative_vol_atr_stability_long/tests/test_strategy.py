import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.relative_vol_atr_stability_long import (
    RelativeVolAtrStabilityLong,
    RelativeVolAtrStabilityLongConfig,
)


def _bar(o: float, h: float, l: float, c: float, vol: int, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_int(vol),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RelativeVolAtrStabilityLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RelativeVolAtrStabilityLong(config)
        self.assertEqual(strategy.config.volume_mult, 1.5)

    def test_advance_synthetic_bars(self) -> None:
        config = RelativeVolAtrStabilityLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RelativeVolAtrStabilityLong(config)
        for i in range(40):
            c = 50000.0 + i * 20.0
            strategy._advance(_bar(c - 10, c + 50, c - 50, c, 1000 + i * 10, i), trade=False)
        self.assertTrue(strategy._atr_vol.initialized)


if __name__ == "__main__":
    unittest.main()
