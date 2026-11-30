from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_cci_filtered_momentum_explosion.strategy import (
    DualCciFilteredMomentumExplosion,
)
from strategies.dual_cci_filtered_momentum_explosion.strategy import (
    DualCciFilteredMomentumExplosionConfig,
)
from strategies.dual_cci_filtered_momentum_explosion.strategy import _signal_from_values


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualCciFilteredMomentumExplosionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_period=8,
            sma_period=26,
            momentum_period=5,
            fast_cci_period=34,
            slow_cci_period=55,
            rsi_period=26,
            rsi_threshold=48.0,
            warmup_days=60,
        )
        self.assertIsNotNone(DualCciFilteredMomentumExplosion(config))

    def test_long_signal_requires_all_source_filters(self) -> None:
        signal = _signal_from_values(
            previous_ema=99.0,
            previous_sma=100.0,
            ema=101.0,
            sma=100.0,
            sma_momentum=1.0,
            fast_cci=1.0,
            slow_cci=1.0,
            rsi=49.0,
            rsi_threshold=48.0,
        )
        self.assertEqual(signal, (True, False))

        blocked = _signal_from_values(
            previous_ema=99.0,
            previous_sma=100.0,
            ema=101.0,
            sma=100.0,
            sma_momentum=1.0,
            fast_cci=1.0,
            slow_cci=1.0,
            rsi=48.0,
            rsi_threshold=48.0,
        )
        self.assertEqual(blocked, (False, False))

    def test_short_signal_preserves_source_direction(self) -> None:
        signal = _signal_from_values(
            previous_ema=101.0,
            previous_sma=100.0,
            ema=99.0,
            sma=100.0,
            sma_momentum=-1.0,
            fast_cci=-1.0,
            slow_cci=-1.0,
            rsi=47.0,
            rsi_threshold=48.0,
        )
        self.assertEqual(signal, (False, True))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DualCciFilteredMomentumExplosionConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        self.assertIsNotNone(DualCciFilteredMomentumExplosion(config))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(preset["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
