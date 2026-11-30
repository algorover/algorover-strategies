import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_body_size_reversal_bracket_flip import (
    DailyBodySizeReversalBracketFlip,
    DailyBodySizeReversalBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, *, open_: float | None = None) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    o = open_ if open_ is not None else close + 2000.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{max(o, close) + 100:.2f}"),
        low=Price.from_str(f"{min(o, close) - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{100 + index}.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DailyBodySizeReversalBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.take_profit_pct, 2.0)

    def test_advance_smoke(self) -> None:
        strategy = DailyBodySizeReversalBracketFlip(
            DailyBodySizeReversalBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(10):
            strategy._advance(_bar(50_000.0 - i * 500, i), trade=False)


if __name__ == "__main__":
    unittest.main()
