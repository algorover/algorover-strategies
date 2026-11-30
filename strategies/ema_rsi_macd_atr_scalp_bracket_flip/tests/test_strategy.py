import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_macd_atr_scalp_bracket_flip import (
    EmaRsiMacdAtrScalpBracketFlip,
    EmaRsiMacdAtrScalpBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 300:.2f}"),
        low=Price.from_str(f"{close - 300:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(8000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaRsiMacdAtrScalpBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        EmaRsiMacdAtrScalpBracketFlip(config)

    def test_advance_synthetic_bars(self):
        config = EmaRsiMacdAtrScalpBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMacdAtrScalpBracketFlip(config)
        for i in range(50):
            strategy._advance(_bar(50000.0 + i * 100.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
