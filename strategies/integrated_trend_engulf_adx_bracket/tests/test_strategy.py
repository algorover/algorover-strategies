import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.integrated_trend_engulf_adx_bracket import (
    IntegratedTrendEngulfAdxBracket,
    IntegratedTrendEngulfAdxBracketConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = IntegratedTrendEngulfAdxBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=3,
            ema_slow_length=5,
            rsi_length=3,
            adx_length=3,
            atr_length=3,
            volume_avg_length=3,
            micro_ema_fast=3,
            micro_ema_slow=3,
        )
        self.strategy = IntegratedTrendEngulfAdxBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.rr_ratio, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 40000.0
        for index in range(50):
            close += 100.0 if index % 3 == 0 else -50.0
            bar = _bar(self.bar_type, close + 150, close - 150, close, index * 3600_000_000_000)
            result = self.strategy._advance(bar, trade=False)
            if index >= 40:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
