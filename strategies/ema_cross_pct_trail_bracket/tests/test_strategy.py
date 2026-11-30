import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_pct_trail_bracket import EmaCrossPctTrailBracket, EmaCrossPctTrailBracketConfig


def _day_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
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
        config = EmaCrossPctTrailBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaCrossPctTrailBracket(config)
        self.assertEqual(strategy.config.fast_len, 20)

    def test_advance_runs_without_exception(self) -> None:
        strategy = EmaCrossPctTrailBracket(
            EmaCrossPctTrailBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                fast_len=5,
                slow_len=8,
            )
        )
        price = 100.0
        for i in range(20):
            price += 0.4
            strategy._advance(
                _day_bar(price - 0.1, price + 0.5, price - 0.5, price, i),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()
