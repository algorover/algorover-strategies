import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turtle_decision_system_flip import (
    TurtleDecisionSystemFlip,
    TurtleDecisionSystemFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = TurtleDecisionSystemFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            entry_length_mode1=10,
            exit_length_mode1=5,
            atr_period=5,
        )
        self.strategy = TurtleDecisionSystemFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_units, 4)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 100.0 if index % 2 else -80.0
            bar = _bar(
                self.bar_type,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 20:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
