import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_price_reversal_breakout import (
    DualMovingAveragePriceReversalBreakout,
)
from strategies.dual_moving_average_price_reversal_breakout import (
    DualMovingAveragePriceReversalBreakoutConfig,
)
from strategies.dual_moving_average_price_reversal_breakout.strategy import _SignalEngine


class DualMovingAveragePriceReversalBreakoutTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAveragePriceReversalBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            envelope_period=9,
            percent_above=0.5,
            percent_below=0.5,
            displacement=13,
            reverse=False,
        )
        strategy = DualMovingAveragePriceReversalBreakout(config)
        self.assertEqual(int(strategy.config.reversal_length), 14)
        self.assertEqual(int(strategy.config.k_smoothing), 1)
        self.assertEqual(int(strategy.config.d_length), 3)
        self.assertEqual(float(strategy.config.level), 50.0)
        self.assertEqual(int(strategy.config.envelope_period), 9)
        self.assertEqual(float(strategy.config.percent_above), 0.5)
        self.assertEqual(float(strategy.config.percent_below), 0.5)
        self.assertEqual(int(strategy.config.displacement), 13)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_conditions_and_persistence_match_source(self):
        self.assertEqual(
            _SignalEngine.reversal_position((90.0, 100.0, 105.0), 60.0, 70.0, 50.0, 0),
            1,
        )
        self.assertEqual(
            _SignalEngine.reversal_position((110.0, 100.0, 95.0), 40.0, 30.0, 50.0, 0),
            -1,
        )
        self.assertEqual(
            _SignalEngine.reversal_position((100.0, 100.0, 100.0), 50.0, 50.0, 50.0, -1),
            -1,
        )

    def test_envelope_conditions_preserve_contrarian_direction(self):
        self.assertEqual(_SignalEngine.envelope_position(99.0, 100.0, 0.5, 0.5, 0), 1)
        self.assertEqual(_SignalEngine.envelope_position(101.0, 100.0, 0.5, 0.5, 0), -1)
        self.assertEqual(_SignalEngine.envelope_position(100.0, 100.0, 0.5, 0.5, 1), 1)

    def test_combination_requires_matching_persistent_signals(self):
        self.assertEqual(_SignalEngine.combine_positions(1, 1), 1)
        self.assertEqual(_SignalEngine.combine_positions(-1, -1), -1)
        self.assertEqual(_SignalEngine.combine_positions(1, -1), 0)
        self.assertEqual(_SignalEngine.combine_positions(0, 1), 0)

    def test_indicator_warmup_covers_stochastic_and_displaced_ema(self):
        engine = _SignalEngine(14, 1, 3, 50.0, 9, 0.5, 0.5, 13, False)
        signals = [engine.update(101.0 + i, 99.0 + i, 100.0 + i) for i in range(22)]
        self.assertTrue(all(signal.target == 0 for signal in signals[:21]))
        self.assertIn(signals[-1].target, (-1, 0, 1))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DualMovingAveragePriceReversalBreakoutConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            reversal_length=values["reversal_length"],
            k_smoothing=values["k_smoothing"],
            d_length=values["d_length"],
            level=values["level"],
            envelope_period=values["envelope_period"],
            percent_above=values["percent_above"],
            percent_below=values["percent_below"],
            displacement=values["displacement"],
            reverse=values["reverse"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        required_bars = max(
            int(config.reversal_length) + int(config.k_smoothing) + int(config.d_length) - 2,
            int(config.envelope_period) + int(config.displacement),
        )
        self.assertGreaterEqual(int(config.warmup_days) * 12, required_bars)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_moving_average_price_reversal_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAveragePriceReversalBreakout)
        self.assertIs(descriptor.config_cls, DualMovingAveragePriceReversalBreakoutConfig)

    def test_marketplace_uses_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(payload["slug"], "dual-moving-average-price-reversal-breakout")


if __name__ == "__main__":
    unittest.main()
