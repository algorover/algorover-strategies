import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_down_up_atr_stop_long import (
    ConsecutiveDownUpAtrStopLong,
    ConsecutiveDownUpAtrStopLongConfig,
)


def _two_hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ConsecutiveDownUpAtrStopLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConsecutiveDownUpAtrStopLong(config)
        self.assertEqual(strategy.config.consecutive_bars_down, 3)

    def test_advance_runs_without_exception(self) -> None:
        strategy = ConsecutiveDownUpAtrStopLong(
            ConsecutiveDownUpAtrStopLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            )
        )
        price = 50000.0
        for i in range(30):
            price += -200.0 if i % 5 < 3 else 150.0
            strategy._advance(
                _two_hour_bar(price - 100, price + 200, price - 200, price, i * 7_200_000_000_000),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()
