from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_pattern_oscillation import (
    TriplePatternOscillation,
    TriplePatternOscillationConfig,
)
from strategies.triple_pattern_oscillation.strategy import (
    _rsi,
    _supertrend,
    calculate_signal_snapshot,
)


class TriplePatternOscillationTest(unittest.TestCase):
    def test_package_exports_exact_strategy_pair(self) -> None:
        import strategies.triple_pattern_oscillation as package

        self.assertEqual(
            package.__all__,
            ["TriplePatternOscillationConfig", "TriplePatternOscillation"],
        )
        self.assertTrue(issubclass(TriplePatternOscillationConfig, object))
        self.assertTrue(issubclass(TriplePatternOscillation, object))

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = TriplePatternOscillationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_filter_length=14,
            atr_sma_length=40,
            ema_filter_length=200,
            adx_length=20,
            adx_threshold=25.0,
            supertrend_atr_length=10,
            supertrend_factor=3.0,
            ssl_length=30,
            ssl_channel_multiplier=0.2,
            qqe_rsi_length=6,
            qqe_smoothing=5,
            qqe_factor=3.0,
            qqe_threshold=3.0,
            bollinger_length=50,
            bollinger_multiplier=0.35,
            qqe2_rsi_length=6,
            qqe2_smoothing=5,
            qqe2_factor=1.61,
            qqe2_threshold=3.0,
            stop_atr_length=14,
            stop_atr_multiplier=3.0,
            stop_percent=3.0,
            stop_lookback=30,
            risk_reward_ratio=1.8,
            take_profit_quantity_percent=50.0,
            risk_per_trade_percent=3.0,
        )
        self.assertEqual(config.stop_loss_type, "ATR")
        self.assertTrue(config.long_enabled)
        self.assertTrue(config.short_enabled)
        self.assertFalse(config.trailing_stop_enabled)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TriplePatternOscillationConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertLessEqual(config.take_profit_quantity_percent, 100.0)

    def test_discovery_resolves_local_package(self) -> None:
        resolved = resolve_strategy("triple_pattern_oscillation", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, TriplePatternOscillation)
        self.assertIs(resolved.config_cls, TriplePatternOscillationConfig)

    def test_rsi_preserves_direction(self) -> None:
        rising = _rsi([float(value) for value in range(1, 40)], 6)
        falling = _rsi([float(value) for value in range(40, 1, -1)], 6)
        self.assertEqual(rising[-1], 100.0)
        self.assertEqual(falling[-1], 0.0)

    def test_supertrend_uses_pine_direction_convention(self) -> None:
        closes = [100.0] * 15 + [100.0 + value * 2.0 for value in range(1, 16)]
        highs = [value + 1.0 for value in closes]
        lows = [value - 1.0 for value in closes]
        directions = _supertrend(highs, lows, closes, 10, 3.0)
        self.assertEqual(directions[-1], -1)

    def test_signal_helper_requires_full_warmup(self) -> None:
        closes = [100.0 + index * 0.1 for index in range(40)]
        result = calculate_signal_snapshot(
            [value + 1.0 for value in closes],
            [value - 1.0 for value in closes],
            closes,
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
