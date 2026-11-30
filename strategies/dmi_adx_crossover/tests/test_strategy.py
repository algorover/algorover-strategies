import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dmi_adx_crossover import DmiAdxCrossover, DmiAdxCrossoverConfig
from strategies.dmi_adx_crossover.strategy import (
    _DmiSnapshot,
    _entry_signal,
    _risk_exit_hit,
    _risk_prices,
)


class DmiAdxCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DmiAdxCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            dmi_length=14,
            adx_smoothing=14,
            adx_length=14,
            adx_threshold=25.0,
            stop_loss_pct=1.0,
            take_profit_pct=2.0,
            order_fraction=5/6,
            warmup_days=10,
        )
        strategy = DmiAdxCrossover(config)
        self.assertEqual(strategy.config.adx_threshold, 25.0)
        self.assertEqual(strategy.config.order_fraction, 5/6)

    def test_signal_direction_and_strict_adx_gate(self):
        long_cross = _DmiSnapshot(30.0, 20.0, 25.1, True, False, True)
        short_cross = _DmiSnapshot(20.0, 30.0, 30.0, False, True, True)
        threshold_equal = _DmiSnapshot(30.0, 20.0, 25.0, True, False, True)
        self.assertEqual(_entry_signal(long_cross, 25.0), "long")
        self.assertEqual(_entry_signal(short_cross, 25.0), "short")
        self.assertIsNone(_entry_signal(threshold_equal, 25.0))

    def test_long_and_short_risk_levels(self):
        self.assertEqual(_risk_prices("long", 100.0, 1.0, 2.0), (99.0, 102.0))
        self.assertEqual(_risk_prices("short", 100.0, 1.0, 2.0), (101.0, 98.0))
        self.assertTrue(_risk_exit_hit("long", 100.0, 102.0, 99.5, 99.0, 102.0))
        self.assertTrue(_risk_exit_hit("short", 100.0, 100.5, 98.0, 101.0, 98.0))
        self.assertFalse(_risk_exit_hit("long", 100.0, 101.9, 99.1, 99.0, 102.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DmiAdxCrossoverConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.stop_loss_pct, 0.0)
        self.assertGreater(config.take_profit_pct, 0.0)

    def test_local_discovery(self):
        descriptor = resolve_strategy("dmi_adx_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DmiAdxCrossover)
        self.assertIs(descriptor.config_cls, DmiAdxCrossoverConfig)


if __name__ == "__main__":
    unittest.main()
