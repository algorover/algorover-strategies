import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_trend_trading_strategy import (
    DualMovingAverageCrossoverTrendTradingStrategy,
)
from strategies.dual_moving_average_crossover_trend_trading_strategy import (
    DualMovingAverageCrossoverTrendTradingStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(
        self,
        **overrides,
    ) -> DualMovingAverageCrossoverTrendTradingStrategy:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL",
            ),
            "fast_ema_length": 9,
            "signal_ema_length": 20,
            "trend_ema_length": 200,
        }
        values.update(overrides)
        return DualMovingAverageCrossoverTrendTradingStrategy(
            DualMovingAverageCrossoverTrendTradingStrategyConfig(**values),
        )

    def test_source_defaults_construct_explicitly(self):
        strategy = self.make_strategy()

        self.assertEqual(strategy.config.fast_ema_length, 9)
        self.assertEqual(strategy.config.signal_ema_length, 20)
        self.assertEqual(strategy.config.trend_ema_length, 200)

    def test_advance_emits_long_on_fast_ema_bullish_cross(self):
        strategy = self.make_strategy(fast_ema_length=2, signal_ema_length=3)

        signals = [strategy._advance(close, trade=True) for close in (3.0, 2.0, 1.0, 4.0)]

        self.assertEqual(signals[-1], 1)

    def test_advance_emits_short_when_close_crosses_below_fast_ema(self):
        strategy = self.make_strategy(fast_ema_length=2, signal_ema_length=3)

        strategy._advance(1.0, trade=True)
        strategy._advance(3.0, trade=True)
        signal = strategy._advance(1.0, trade=True)

        self.assertEqual(signal, -1)

    def test_default_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DualMovingAverageCrossoverTrendTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_ema_length=values["fast_ema_length"],
            signal_ema_length=values["signal_ema_length"],
            trend_ema_length=values["trend_ema_length"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_ema_length, config.signal_ema_length)
        self.assertLess(config.signal_ema_length, config.trend_ema_length)
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
