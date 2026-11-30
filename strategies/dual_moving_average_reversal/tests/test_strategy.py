import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_reversal import DualMovingAverageReversal
from strategies.dual_moving_average_reversal import DualMovingAverageReversalConfig


class DualMovingAverageReversalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            move_limit=70.0,
            ma_length=200,
        )
        strategy = DualMovingAverageReversal(config)
        self.assertEqual(float(strategy.config.move_limit), 70.0)
        self.assertEqual(int(strategy.config.ma_length), 200)

    def test_long_and_short_entries_match_source_rules(self):
        bearish = (
            (110.0, 111.0, 99.0, 100.0),
            (108.0, 109.0, 97.0, 98.0),
            (107.0, 108.0, 96.0, 97.0),
        )
        long_signals = DualMovingAverageReversal._evaluate_signals(bearish, 100.0, 70.0)
        self.assertTrue(long_signals.enter_long)
        self.assertFalse(long_signals.enter_short)

        bullish = (
            (90.0, 101.0, 89.0, 100.0),
            (92.0, 103.0, 91.0, 102.0),
            (93.0, 104.0, 92.0, 103.0),
        )
        short_signals = DualMovingAverageReversal._evaluate_signals(bullish, 110.0, 70.0)
        self.assertTrue(short_signals.enter_short)
        self.assertFalse(short_signals.enter_long)

    def test_short_entry_requires_close_below_initialized_sma(self):
        bullish = (
            (90.0, 101.0, 89.0, 100.0),
            (92.0, 103.0, 91.0, 102.0),
            (93.0, 104.0, 92.0, 103.0),
        )
        self.assertFalse(
            DualMovingAverageReversal._evaluate_signals(bullish, None, 70.0).enter_short,
        )
        self.assertFalse(
            DualMovingAverageReversal._evaluate_signals(bullish, 100.0, 70.0).enter_short,
        )

    def test_exit_thresholds_use_previous_bar(self):
        long_exit_bars = (
            (100.0, 102.0, 98.0, 101.0),
            (101.0, 105.0, 99.0, 102.0),
            (102.0, 107.0, 101.0, 106.0),
        )
        short_exit_bars = (
            (100.0, 102.0, 98.0, 99.0),
            (99.0, 101.0, 95.0, 97.0),
            (97.0, 98.0, 93.0, 94.0),
        )
        self.assertTrue(
            DualMovingAverageReversal._evaluate_signals(long_exit_bars, 110.0, 70.0).exit_long,
        )
        self.assertTrue(
            DualMovingAverageReversal._evaluate_signals(short_exit_bars, 110.0, 70.0).exit_short,
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMovingAverageReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            move_limit=strategy_values["move_limit"],
            ma_length=strategy_values["ma_length"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(int(config.warmup_days) * 24 * 60, int(config.ma_length) * 5)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_moving_average_reversal",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageReversal)
        self.assertIs(descriptor.config_cls, DualMovingAverageReversalConfig)


if __name__ == "__main__":
    unittest.main()
