import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adaptive_momentum_sma_supertrend import (
    AdaptiveMomentumSmaSupertrend,
    AdaptiveMomentumSmaSupertrendConfig,
)
from strategies.adaptive_momentum_sma_supertrend.strategy import _PineAtr, _SignalState


class AdaptiveMomentumSmaSupertrendTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = AdaptiveMomentumSmaSupertrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=1.0,
        )
        strategy = AdaptiveMomentumSmaSupertrend(config)

        self.assertEqual(strategy.config.sma_fast_period, 20)
        self.assertEqual(strategy.config.sma_slow_period, 50)
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.atr_multiplier, 3.0)
        self.assertTrue(strategy.config.change_atr)
        self.assertEqual(strategy.config.take_profit_percent, 1.0)
        self.assertEqual(strategy.config.order_fraction, 1.0)
        self.assertEqual(strategy.config.max_equivalent_leverage, None)

    def test_signal_direction_requires_cross_and_matching_trend(self):
        state = _SignalState(
            sma_fast_period=2,
            sma_slow_period=3,
            atr_period=1,
            atr_multiplier=1.0,
            change_atr=True,
        )

        outputs = [
            state.update(5.5, 4.5, 5.0),
            state.update(4.5, 3.5, 4.0),
            state.update(3.5, 2.5, 3.0),
            state.update(6.5, 5.5, 6.0),
            state.update(2.5, 1.5, 2.0),
            state.update(1.5, 0.5, 1.0),
        ]

        self.assertEqual(outputs[3], (True, False, 1))
        self.assertEqual(outputs[5], (False, True, -1))

    def test_change_atr_preserves_the_source_first_bar_difference(self):
        pine_atr = _PineAtr(period=2, use_wilder=True)
        simple_tr = _PineAtr(period=2, use_wilder=False)

        self.assertIsNone(pine_atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(simple_tr.update(11.0, 9.0, 10.0))
        self.assertEqual(pine_atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertIsNone(simple_tr.update(13.0, 10.0, 12.0))
        self.assertEqual(simple_tr.update(12.0, 8.0, 9.0), 3.5)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = AdaptiveMomentumSmaSupertrendConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        # 预热结束时慢均线必须已经就绪，不能把初始化阶段算进正式评估。
        bars = int(strategy_config.warmup_days * 86400 / strategy_config.bar_type.spec.timedelta.total_seconds())
        state = AdaptiveMomentumSmaSupertrend(strategy_config)._signals
        for _ in range(bars):
            state.update(101.0, 99.0, 100.0)
        self.assertIsNotNone(state.slow_sma.value)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "adaptive_momentum_sma_supertrend",
         strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, AdaptiveMomentumSmaSupertrendConfig)
        self.assertIs(descriptor.strategy_cls, AdaptiveMomentumSmaSupertrend)


if __name__ == "__main__":
    unittest.main()
