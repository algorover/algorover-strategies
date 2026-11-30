import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakout_optimization import (
    MomentumBreakoutOptimization,
    MomentumBreakoutOptimizationConfig,
)
from strategies.momentum_breakout_optimization.strategy import _PMaxSignalModel


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MomentumBreakoutOptimizationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            atr_period=10,
            atr_multiplier=3.0,
            ma_period=10,
            enable_ma_cross_signals=True,
            enable_price_cross_signals=False,
            use_position_sizing=True,
            risk_percent=0.5,
        )
        strategy = MomentumBreakoutOptimization(config)
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.atr_multiplier, 3.0)
        self.assertEqual(strategy.config.ma_period, 10)
        self.assertTrue(strategy.config.enable_ma_cross_signals)
        self.assertFalse(strategy.config.enable_price_cross_signals)
        self.assertTrue(strategy.config.use_position_sizing)
        self.assertEqual(strategy.config.risk_percent, 0.5)

    def test_model_emits_both_ma_crossover_directions(self):
        model = _PMaxSignalModel(atr_period=2, atr_multiplier=1.0, ma_period=2)
        updates = []
        for price in (10.0, 11.0, 12.0, 8.0, 7.0, 13.0, 14.0):
            update = model.update(price + 0.5, price - 0.5, price)
            if update is not None:
                updates.append(update)
        self.assertTrue(any(update.ma_cross_down for update in updates))
        self.assertTrue(any(update.ma_cross_up for update in updates))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        instrument_id = InstrumentId.from_str(values["instrument_id"])
        bar_type = BarType.from_str(values["bar_type"])
        config = MomentumBreakoutOptimizationConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            atr_period=values["atr_period"],
            atr_multiplier=values["atr_multiplier"],
            ma_period=values["ma_period"],
            enable_ma_cross_signals=values["enable_ma_cross_signals"],
            enable_price_cross_signals=values["enable_price_cross_signals"],
            use_position_sizing=values["use_position_sizing"],
            risk_percent=values["risk_percent"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        warmup_bars = config.warmup_days * 24 * 12
        self.assertGreaterEqual(warmup_bars, max(config.atr_period, config.ma_period, 20))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))

    def test_local_discovery(self):
        descriptor = resolve_strategy("momentum_breakout_optimization", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MomentumBreakoutOptimization)
        self.assertIs(descriptor.config_cls, MomentumBreakoutOptimizationConfig)


if __name__ == "__main__":
    unittest.main()
