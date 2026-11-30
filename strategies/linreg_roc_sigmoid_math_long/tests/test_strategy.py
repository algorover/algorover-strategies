import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.linreg_roc_sigmoid_math_long import (
    LinregRocSigmoidMathLong,
    LinregRocSigmoidMathLongConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = LinregRocSigmoidMathLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            linreg_length=5,
            ema_length=8,
        )
        self.strategy = LinregRocSigmoidMathLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.sigmoid_threshold, 0.5)

    def test_advance_numeric_path(self) -> None:
        close = 42000.0
        for index in range(30):
            close += 100.0
            bar = _bar(self.bar_type, close, index * 86_400_000_000_000)
            result = self.strategy._advance(bar=bar, trade=False)
            if index >= 15:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
