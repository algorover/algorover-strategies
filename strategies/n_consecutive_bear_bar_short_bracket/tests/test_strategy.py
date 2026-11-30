import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.n_consecutive_bear_bar_short_bracket import (
    NConsecutiveBearBarShortBracket,
    NConsecutiveBearBarShortBracketConfig,
)
from strategies.n_consecutive_bear_bar_short_bracket.strategy import n_bars_down_state


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
        self.config = NConsecutiveBearBarShortBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            n_length=2,
        )
        self.strategy = NConsecutiveBearBarShortBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.n_length, 2)

    def test_n_bars_down_state(self) -> None:
        counter, pos, price = n_bars_down_state(
            close=98.0,
            prev_close=99.0,
            prev_open=100.0,
            counter=1,
            n_length=2,
            pos_price=0.0,
        )
        self.assertEqual(counter, 2)
        self.assertEqual(pos, -1)
        self.assertEqual(price, 98.0)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(20):
            open_ = close + 1.0
            close = open_ - 2.0
            bar = _bar(self.bar_type, open_, open_ + 1.0, close - 1.0, close, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
