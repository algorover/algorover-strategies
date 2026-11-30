import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_extreme_fraction_trade import RsiExtremeFractionTrade, RsiExtremeFractionTradeConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 14_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RsiExtremeFractionTradeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = RsiExtremeFractionTrade(config)
        self.assertEqual(strategy.config.rsi_length, 14)

    def test_advance_runs_without_error(self):
        config = RsiExtremeFractionTradeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = RsiExtremeFractionTrade(config)
        closes = [100.0 + i * 0.3 for i in range(40)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(close, trade=False)
        signal = strategy._advance(closes[-1], trade=True)
        self.assertIn(signal, (None, "buy", "sell"))


if __name__ == "__main__":
    unittest.main()
