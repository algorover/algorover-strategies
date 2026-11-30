from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.double_momentum_reversal_hybrid import DoubleMomentumReversalHybrid
from strategies.double_momentum_reversal_hybrid import DoubleMomentumReversalHybridConfig
from strategies.double_momentum_reversal_hybrid.strategy import combined_signal
from strategies.double_momentum_reversal_hybrid.strategy import csi_state
from strategies.double_momentum_reversal_hybrid.strategy import reversal_state
from strategies.double_momentum_reversal_hybrid.strategy import signal_series


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def source_default_config(**overrides) -> DoubleMomentumReversalHybridConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "reversal_length": 14,
        "k_smoothing": 1,
        "d_length": 3,
        "level": 50.0,
        "point_value": 50.0,
        "margin": 3000.0,
        "commission": 10.0,
        "csi_length": 14,
        "trade_reverse": False,
        "warmup_days": 3,
    }
    values.update(overrides)
    return DoubleMomentumReversalHybridConfig(**values)


class DoubleMomentumReversalHybridTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(DoubleMomentumReversalHybridConfig, StrategyConfig))
        self.assertTrue(issubclass(DoubleMomentumReversalHybrid, Strategy))

    def test_source_defaults_construct_explicitly(self) -> None:
        strategy = DoubleMomentumReversalHybrid(source_default_config())
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(float(strategy.config.level), 50.0)
        self.assertEqual(float(strategy.config.point_value), 50.0)
        self.assertEqual(float(strategy.config.margin), 3000.0)
        self.assertEqual(float(strategy.config.commission), 10.0)
        self.assertEqual(strategy.config.csi_length, 14)
        self.assertFalse(strategy.config.trade_reverse)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DoubleMomentumReversalHybridConfig(**strategy_values)
        strategy = DoubleMomentumReversalHybrid(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertGreater(config.warmup_days, 0)

    def test_reversal_state_preserves_source_direction_and_memory(self) -> None:
        self.assertEqual(
            reversal_state(
                close_two_bars_ago=98.0,
                close_one_bar_ago=99.0,
                close=100.0,
                fast_stochastic=60.0,
                slow_stochastic=70.0,
                level=50.0,
                previous=-1,
            ),
            1,
        )
        self.assertEqual(
            reversal_state(
                close_two_bars_ago=102.0,
                close_one_bar_ago=101.0,
                close=100.0,
                fast_stochastic=40.0,
                slow_stochastic=30.0,
                level=50.0,
                previous=1,
            ),
            -1,
        )
        self.assertEqual(
            reversal_state(
                close_two_bars_ago=100.0,
                close_one_bar_ago=101.0,
                close=100.0,
                fast_stochastic=50.0,
                slow_stochastic=50.0,
                level=50.0,
                previous=-1,
            ),
            -1,
        )

    def test_csi_and_combination_preserve_source_inequalities(self) -> None:
        self.assertEqual(csi_state(csi=9.0, csi_average=10.0, previous=-1), 1)
        self.assertEqual(csi_state(csi=11.0, csi_average=10.0, previous=1), -1)
        self.assertEqual(csi_state(csi=10.0, csi_average=10.0, previous=1), 1)
        self.assertEqual(combined_signal(reversal=1, csi=1, trade_reverse=False), 1)
        self.assertEqual(combined_signal(reversal=-1, csi=-1, trade_reverse=False), -1)
        self.assertEqual(combined_signal(reversal=1, csi=-1, trade_reverse=False), 0)
        self.assertEqual(combined_signal(reversal=1, csi=1, trade_reverse=True), -1)

    def test_signal_series_has_source_warmup_and_valid_positions(self) -> None:
        closes = [100.0 + index * 0.15 + (index % 7) * 0.4 for index in range(90)]
        highs = [close + 1.0 + (index % 3) * 0.1 for index, close in enumerate(closes)]
        lows = [close - 1.0 - (index % 4) * 0.1 for index, close in enumerate(closes)]
        signals = signal_series(
            highs=highs,
            lows=lows,
            closes=closes,
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            point_value=50.0,
            margin=3000.0,
            commission=10.0,
            csi_length=14,
            trade_reverse=False,
        )
        self.assertEqual(len(signals), len(closes))
        self.assertTrue(all(signal == 0 for signal in signals[:53]))
        self.assertTrue(set(signals).issubset({-1, 0, 1}))

    def test_invalid_config_and_series_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DoubleMomentumReversalHybrid(source_default_config(level=101.0))
        with self.assertRaises(ValueError):
            DoubleMomentumReversalHybrid(source_default_config(warmup_days=2))
        with self.assertRaises(ValueError):
            signal_series(
                highs=[2.0],
                lows=[1.0, 1.0],
                closes=[1.5],
                reversal_length=14,
                k_smoothing=1,
                d_length=3,
                level=50.0,
                point_value=50.0,
                margin=3000.0,
                commission=10.0,
                csi_length=14,
                trade_reverse=False,
            )


if __name__ == "__main__":
    unittest.main()
