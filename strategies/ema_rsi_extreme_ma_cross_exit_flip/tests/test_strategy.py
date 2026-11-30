import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_extreme_ma_cross_exit_flip import (
    EmaRsiExtremeMaCrossExitFlip,
    EmaRsiExtremeMaCrossExitFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int, *, spread: float = 800.0) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 100:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EmaRsiExtremeMaCrossExitFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            trend_ma_length=20,
            short_ma_length=5,
            long_ma_length=10,
            rsi_length=5,
        )
        self.strategy = EmaRsiExtremeMaCrossExitFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.oversold_level, 20.0)

    def test_advance_numeric_path(self) -> None:
        close = 45000.0
        for index in range(30):
            close += 500.0 if index % 2 == 0 else -800.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index >= 22:
                self.assertTrue(result is None or isinstance(result, dict))


if __name__ == "__main__":
    unittest.main()
