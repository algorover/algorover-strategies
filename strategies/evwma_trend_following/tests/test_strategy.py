from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.evwma_trend_following import EvwmaTrendFollowing
from strategies.evwma_trend_following import EvwmaTrendFollowingConfig
from strategies.evwma_trend_following.strategy import EvwmaLine
from strategies.evwma_trend_following.strategy import SignalEngine


class EvwmaLineTest(unittest.TestCase):
    def test_line_uses_rolling_volume_period_and_recursive_value(self) -> None:
        line = EvwmaLine(2)
        self.assertIsNone(line.update(close=10.0, volume=1.0))
        self.assertEqual(line.update(close=14.0, volume=3.0), 14.0)
        self.assertAlmostEqual(line.update(close=10.0, volume=1.0), 13.0)

    def test_zero_volume_period_is_unavailable_and_reseeds(self) -> None:
        line = EvwmaLine(2)
        self.assertIsNone(line.update(close=10.0, volume=0.0))
        self.assertIsNone(line.update(close=11.0, volume=0.0))
        self.assertEqual(line.update(close=12.0, volume=1.0), 12.0)


class SignalEngineTest(unittest.TestCase):
    def test_crossunder_and_crossover_preserve_source_direction(self) -> None:
        engine = SignalEngine(fast_sum_length=2, slow_sum_length=3)
        signals = [
            engine.update(close=close, volume=1.0)
            for close in (10.0, 10.0, 10.0, 5.0, 5.0, 15.0, 15.0)
        ]
        self.assertIn("SHORT", signals)
        self.assertIn("LONG", signals)
        self.assertLess(signals.index("SHORT"), signals.index("LONG"))


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = EvwmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_sum_length, 10)
        self.assertEqual(config.slow_sum_length, 20)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = EvwmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_sum_length=values["fast_sum_length"],
            slow_sum_length=values["slow_sum_length"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        strategy = EvwmaTrendFollowing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_sum_length, config.slow_sum_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_sum_length)
        self.assertIsInstance(strategy, EvwmaTrendFollowing)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            EvwmaTrendFollowing(
                EvwmaTrendFollowingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
                    ),
                )
            )


if __name__ == "__main__":
    unittest.main()
