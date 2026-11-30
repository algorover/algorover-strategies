import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.anchored_vwap_cvd_dip_rip_bracket import (
    AnchoredVwapCvdDipRipBracket,
    AnchoredVwapCvdDipRipBracketConfig,
)


def _bar(close: float, volume: int, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AnchoredVwapCvdDipRipBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = AnchoredVwapCvdDipRipBracket(config)
        self.assertEqual(strategy.config.sl_lookback, 200)

    def test_advance_synthetic_bars(self):
        config = AnchoredVwapCvdDipRipBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sl_lookback=30,
            warmup_days=40,
        )
        strategy = AnchoredVwapCvdDipRipBracket(config)
        for i in range(35):
            strategy._advance(_bar(100.0 + i, 100 + i, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
