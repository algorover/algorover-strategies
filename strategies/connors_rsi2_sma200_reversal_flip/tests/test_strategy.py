import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.connors_rsi2_sma200_reversal_flip import (
    ConnorsRsi2Sma200ReversalFlip,
    ConnorsRsi2Sma200ReversalFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ConnorsRsi2Sma200ReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConnorsRsi2Sma200ReversalFlip(config)
        self.assertEqual(strategy.config.rsi_length, 2)
        self.assertEqual(strategy.config.ma_length, 200)

    def test_advance_synthetic_bars(self) -> None:
        config = ConnorsRsi2Sma200ReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConnorsRsi2Sma200ReversalFlip(config)
        for i in range(210):
            strategy._advance(_bar(100.0 + (i % 7) * 0.3, i), trade=False)


if __name__ == "__main__":
    unittest.main()
