import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.first_hour_ema_vwap_atr_bracket import FirstHourEmaVwapAtrBracket, FirstHourEmaVwapAtrBracketConfig


def _bar(close: float, ts: int, *, high: float | None = None, low: float | None = None, volume: int = 100) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    hi = high if high is not None else close + 1.0
    lo = low if low is not None else close - 1.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FirstHourEmaVwapAtrBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FirstHourEmaVwapAtrBracket(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_synthetic_bars(self):
        config = FirstHourEmaVwapAtrBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FirstHourEmaVwapAtrBracket(config)
        for i in range(30):
            strategy._advance(_bar(100.0 + i * 0.3, i * 1_000_000_000), trade=False)


if __name__ == "__main__":
    unittest.main()
