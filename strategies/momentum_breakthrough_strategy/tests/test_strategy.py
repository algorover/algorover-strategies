from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakthrough_strategy import MomentumBreakthroughStrategy
from strategies.momentum_breakthrough_strategy import MomentumBreakthroughStrategyConfig
from strategies.momentum_breakthrough_strategy.strategy import MomentumBreakthroughSignalEngine
from strategies.momentum_breakthrough_strategy.strategy import PineCci
from strategies.momentum_breakthrough_strategy.strategy import SignalSnapshot


class IndicatorTest(unittest.TestCase):
    def test_cci_uses_close_and_source_mean_deviation(self) -> None:
        indicator = PineCci(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertAlmostEqual(indicator.update(3.0), 100.0)


class StrategyContractTest(unittest.TestCase):
    def _config(self) -> MomentumBreakthroughStrategyConfig:
        return MomentumBreakthroughStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = self._config()
        self.assertEqual(
            (
                config.sma_fast_period,
                config.sma_mid_fast_period,
                config.sma_mid_slow_period,
                config.sma_slow_period,
            ),
            (5, 10, 20, 40),
        )
        self.assertEqual(config.cci_period, 20)
        self.assertEqual(config.cci_threshold, 100.0)
        self.assertEqual((config.psar_start, config.psar_increment, config.psar_maximum), (0.01, 0.01, 0.2))
        self.assertEqual((config.dmi_period, config.adx_period), (14, 14))
        self.assertEqual((config.directional_threshold, config.adx_threshold), (10.0, 20.0))
        self.assertEqual(config.order_quantity, 1.0)

    def test_source_direction_is_not_normalized(self) -> None:
        engine = MomentumBreakthroughSignalEngine(5, 10, 20, 40, 20, 100.0, 0.01, 0.01, 0.2, 14, 14, 10.0, 20.0)
        engine.sma_fast.update = lambda close: 1.0
        engine.sma_mid_fast.update = lambda close: 2.0
        engine.sma_mid_slow.update = lambda close: 3.0
        engine.sma_slow.update = lambda close: 4.0
        engine.cci.update = lambda close: -101.0
        engine.sar.update = lambda high, low, close: close + 1.0
        engine.dmi.update = lambda high, low, close: (9.0, 50.0, 21.0)
        self.assertEqual(engine.update(11.0, 9.0, 10.0), SignalSnapshot(True, False))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source three-minute timeframe"):
            MomentumBreakthroughStrategy(
                MomentumBreakthroughStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                )
            )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MomentumBreakthroughStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        strategy = MomentumBreakthroughStrategy(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(config.warmup_days, 1)
        self.assertIsInstance(strategy, MomentumBreakthroughStrategy)

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("momentum_breakthrough_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MomentumBreakthroughStrategy)
        self.assertIs(descriptor.config_cls, MomentumBreakthroughStrategyConfig)


if __name__ == "__main__":
    unittest.main()
