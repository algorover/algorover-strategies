import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.inside_bar_liquidity_atr_bracket_flip import (
    InsideBarLiquidityAtrBracketFlip,
    InsideBarLiquidityAtrBracketFlipConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("15"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = InsideBarLiquidityAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback, 20)
        self.assertEqual(config.stop_atr_multiple, 2.0)

    def test_advance_warms_liquidity_path(self) -> None:
        strategy = InsideBarLiquidityAtrBracketFlip(
            InsideBarLiquidityAtrBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                lookback=5,
                atr_length=3,
            )
        )
        signals = None
        close = 100.0
        for i in range(12):
            close += 0.4
            signals = strategy._advance(_bar(close + 1, close - 1, close, i + 1), trade=True)
        if signals is not None:
            self.assertIn("long", signals)
            self.assertIn("short", signals)


if __name__ == "__main__":
    unittest.main()
