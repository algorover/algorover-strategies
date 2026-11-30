import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_threshold_triple_rma import (
    DynamicThresholdTripleRma,
    DynamicThresholdTripleRmaConfig,
)
from strategies.dynamic_threshold_triple_rma.strategy import _Rma, _Rsi


class IndicatorTests(unittest.TestCase):
    def test_rma_uses_sma_seed_then_wilder_updates(self) -> None:
        rma = _Rma(3)
        self.assertIsNone(rma.update(1.0))
        self.assertIsNone(rma.update(2.0))
        self.assertEqual(rma.update(3.0), 2.0)
        self.assertAlmostEqual(rma.update(5.0), 3.0)

    def test_rsi_matches_flat_and_directional_boundaries(self) -> None:
        flat = _Rsi(3)
        for close in [10.0, 10.0, 10.0, 10.0]:
            value = flat.update(close)
        self.assertEqual(value, 50.0)

        rising = _Rsi(3)
        for close in [10.0, 11.0, 12.0, 13.0]:
            value = rising.update(close)
        self.assertEqual(value, 100.0)


class StrategyTests(unittest.TestCase):
    def _config(self, **overrides) -> DynamicThresholdTripleRmaConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "fast_rma_length": 2,
            "mid_rma_length": 3,
            "slow_rma_length": 4,
            "rsi_length": 2,
        }
        values.update(overrides)
        return DynamicThresholdTripleRmaConfig(**values)

    def test_fmz_defaults_are_representable(self) -> None:
        config = DynamicThresholdTripleRmaConfig(
            instrument_id=InstrumentId.from_str("TRXUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("TRXUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_rma_length=9,
            mid_rma_length=21,
            slow_rma_length=50,
            rsi_length=8,
            stop_loss_ticks=10.0,
            forex_threshold_pct=0.12,
            gold_threshold_pct=0.15,
            crypto_threshold_pct=0.25,
            market_type="FOREX",
        )
        self.assertEqual(config.fast_rma_length, 9)
        self.assertEqual(config.market_type, "FOREX")

    def test_long_signal_preserves_cross_and_previous_high_rules(self) -> None:
        strategy = DynamicThresholdTripleRma(self._config())
        for close in [10.0, 11.0, 12.0, 11.0]:
            strategy._advance_values(close, close + 0.2, close - 0.2)
        signal = strategy._advance_values(13.0, 13.2, 12.8)
        self.assertIsNotNone(signal)
        self.assertTrue(signal.long)
        self.assertFalse(signal.short)

    def test_short_signal_preserves_cross_and_previous_low_rules(self) -> None:
        strategy = DynamicThresholdTripleRma(self._config())
        for close in [13.0, 12.0, 11.0, 12.0]:
            strategy._advance_values(close, close + 0.2, close - 0.2)
        signal = strategy._advance_values(10.0, 10.2, 9.8)
        self.assertIsNotNone(signal)
        self.assertFalse(signal.long)
        self.assertTrue(signal.short)

    def test_threshold_changes_plot_state_not_entry_conditions(self) -> None:
        low_threshold = DynamicThresholdTripleRma(self._config(forex_threshold_pct=0.01))
        high_threshold = DynamicThresholdTripleRma(self._config(forex_threshold_pct=99.0))
        low_signal = high_signal = None
        for close in [10.0, 11.0, 12.0, 11.0, 13.0]:
            low_signal = low_threshold._advance_values(close, close + 0.2, close - 0.2)
            high_signal = high_threshold._advance_values(close, close + 0.2, close - 0.2)
        self.assertIsNotNone(low_signal)
        self.assertIsNotNone(high_signal)
        self.assertEqual(low_signal.long, high_signal.long)
        self.assertNotEqual(low_signal.trending, high_signal.trending)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicThresholdTripleRmaConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_rma_length + 1)


if __name__ == "__main__":
    unittest.main()
