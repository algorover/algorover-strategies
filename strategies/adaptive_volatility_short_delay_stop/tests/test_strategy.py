import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_volatility_short_delay_stop import (
    AdaptiveVolatilityShortDelayStop,
    AdaptiveVolatilityShortDelayStopConfig,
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
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = AdaptiveVolatilityShortDelayStopConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000.0, order_fraction=0.1,
        )
        self.strategy = AdaptiveVolatilityShortDelayStop(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.delay_minutes, 10)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(260):
            close += -5.0 if index % 5 else 12.0
            bar = _bar(
                self.bar_type,
                high=close + 40.0,
                low=close - 40.0,
                close=close,
                ts=(index + 1) * 3_600_000_000_000,
            )
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
