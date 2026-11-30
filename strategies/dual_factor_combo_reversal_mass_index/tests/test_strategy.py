import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_factor_combo_reversal_mass_index import (
    DualFactorComboReversalMassIndex,
    DualFactorComboReversalMassIndexConfig,
)
from strategies.dual_factor_combo_reversal_mass_index.strategy import _SignalState


class DualFactorComboReversalMassIndexTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualFactorComboReversalMassIndexConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stoch_length=14,
            k_smoothing=1,
            d_length=3,
            reversal_level=50.0,
            mass_ema_length=9,
            mass_sum_length=25,
            mass_trigger=26.5,
            reverse=False,
        )
        strategy = DualFactorComboReversalMassIndex(config)
        self.assertEqual(strategy.config.mass_trigger, 26.5)
        self.assertFalse(strategy.config.reverse)

    def test_long_signal_preserves_source_direction(self):
        state = _SignalState(
            stoch_length=3,
            k_smoothing=1,
            d_length=2,
            reversal_level=50.0,
            mass_ema_length=1,
            mass_sum_length=1,
            mass_trigger=1.1,
            reverse=False,
        )
        bars = (
            (100.0, 0.0, 10.0),
            (100.0, 0.0, 20.0),
            (100.0, 0.0, 60.0),
            (127.0, 0.0, 70.0),
        )
        signals = [state.update(*bar) for bar in bars]
        self.assertEqual(signals[-1], 1)

    def test_short_signal_and_reverse_option(self):
        state = _SignalState(
            stoch_length=3,
            k_smoothing=1,
            d_length=2,
            reversal_level=50.0,
            mass_ema_length=1,
            mass_sum_length=1,
            mass_trigger=0.9,
            reverse=False,
        )
        bars = (
            (100.0, 0.0, 90.0),
            (100.0, 0.0, 80.0),
            (100.0, 0.0, 40.0),
            (100.0, -27.0, 30.0),
        )
        signals = [state.update(*bar) for bar in bars]
        self.assertEqual(signals[-1], -1)
        self.assertEqual(_SignalState.combine(-1, -1, True), 1)
        self.assertEqual(_SignalState.combine(1, -1, False), 0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_config = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy_config["instrument_id"])
        bar_type = BarType.from_str(strategy_config["bar_type"])
        config = DualFactorComboReversalMassIndexConfig(
            **{
                **strategy_config,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            },
        )
        self.assertIsInstance(DualFactorComboReversalMassIndex(config), DualFactorComboReversalMassIndex)
        self.assertEqual(bar_type.instrument_id, instrument_id)
        discovered = resolve_strategy("dual_factor_combo_reversal_mass_index", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(discovered.strategy_cls, DualFactorComboReversalMassIndex)
        self.assertIs(discovered.config_cls, DualFactorComboReversalMassIndexConfig)


if __name__ == "__main__":
    unittest.main()
