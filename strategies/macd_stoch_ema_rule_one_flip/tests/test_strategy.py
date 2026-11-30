import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_stoch_ema_rule_one_flip import (
    MacdStochEmaRuleOneFlip,
    MacdStochEmaRuleOneFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = MacdStochEmaRuleOneFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            macd_fast_length=5,
            macd_slow_length=8,
            macd_signal_length=3,
            stochastic_length=5,
            ema_signal_length=5,
            stoch_smooth_k=3,
            stoch_smooth_d=3,
        )
        self.strategy = MacdStochEmaRuleOneFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stochastic_overbought, 80.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        last = None
        for index in range(80):
            close += 30.0 if index % 2 else -15.0
            last = self.strategy._advance(_bar(self.bar_type, close, index * 86_400_000_000_000), trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
