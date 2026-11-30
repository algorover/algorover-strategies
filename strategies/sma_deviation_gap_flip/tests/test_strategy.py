import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma_deviation_gap_flip import SmaDeviationGapFlip, SmaDeviationGapFlipConfig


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
        config = SmaDeviationGapFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        SmaDeviationGapFlip(config)

    def test_advance_runs_without_exception(self) -> None:
        strategy = SmaDeviationGapFlip(
            SmaDeviationGapFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                sma_length=3,
            )
        )
        price = 100.0
        for i in range(20):
            price += 5.0 if i % 3 == 0 else -3.0
            strategy._advance(
                _day_bar(price - 1, price + 2, price - 2, price, i * 86_400_000_000_000),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()
