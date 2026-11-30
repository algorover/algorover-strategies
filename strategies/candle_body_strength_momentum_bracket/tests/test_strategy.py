import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candle_body_strength_momentum_bracket import (
    CandleBodyStrengthMomentumBracket,
    CandleBodyStrengthMomentumBracketConfig,
)


def _bar(spec: str, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 40:.2f}"),
        low=Price.from_str(f"{close - 40:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CandleBodyStrengthMomentumBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        CandleBodyStrengthMomentumBracket(config)

    def test_advance_synthetic_bars(self):
        config = CandleBodyStrengthMomentumBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CandleBodyStrengthMomentumBracket(config)
        for i in range(30):
            strategy._advance(_bar("1-HOUR-LAST-EXTERNAL", 50000.0 + i * 20, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
