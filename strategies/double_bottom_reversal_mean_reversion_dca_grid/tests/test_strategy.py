from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_bottom_reversal_mean_reversion_dca_grid.strategy import DoubleBottomReversalMeanReversionDcaGridConfig
from strategies.double_bottom_reversal_mean_reversion_dca_grid.strategy import DoubleBottomState


class DoubleBottomStateTest(unittest.TestCase):
    def test_source_defaults_and_exact_grid_arithmetic(self) -> None:
        state = DoubleBottomState(
            atr_length=14,
            reward_multiplier=5,
            volatility_length=5,
            volatility_multiplier=0.5,
        )
        setup = None
        for index in range(11):
            setup = state.update(high=110.0, low=100.0 + index, close=105.0, tick_size=0.1, is_flat=True)
            self.assertIsNone(setup)
        state.update(high=110.0, low=90.0, close=100.0, tick_size=0.1, is_flat=True)
        state.update(high=110.0, low=90.0, close=100.0, tick_size=0.1, is_flat=True)
        setup = state.update(high=110.0, low=91.0, close=100.0, tick_size=0.1, is_flat=True)

        self.assertIsNotNone(setup)
        assert setup is not None
        # The final six ranges total 62, and Pine divides by five.
        self.assertEqual(setup.entries, (96.2, 94.65, 93.1, 91.55))
        self.assertAlmostEqual(setup.stop, 89.9)
        self.assertAlmostEqual(setup.target, 150.5)

    def test_setup_requires_flat_position_and_strict_current_reversal(self) -> None:
        state = DoubleBottomState(
            atr_length=3,
            reward_multiplier=5,
            volatility_length=2,
            volatility_multiplier=0.5,
        )
        state.update(high=11.0, low=10.0, close=10.5, tick_size=0.1, is_flat=True)
        state.update(high=11.0, low=10.0, close=10.5, tick_size=0.1, is_flat=True)
        self.assertIsNone(
            state.update(high=11.0, low=11.0, close=10.5, tick_size=0.1, is_flat=False),
        )

    def test_explicit_config_uses_fmz_numeric_defaults(self) -> None:
        config = DoubleBottomReversalMeanReversionDcaGridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.reward_multiplier, 5)
        self.assertEqual(config.volatility_length, 5)
        self.assertEqual(config.volatility_multiplier, 0.5)
        self.assertEqual(config.candles_to_wait, 4)
        self.assertEqual(config.source_initial_capital, 50000.0)


class RecommendedPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        preset = json.loads((package_root / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DoubleBottomReversalMeanReversionDcaGridConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            atr_length=strategy["atr_length"],
            reward_multiplier=strategy["reward_multiplier"],
            volatility_length=strategy["volatility_length"],
            volatility_multiplier=strategy["volatility_multiplier"],
            candles_to_wait=strategy["candles_to_wait"],
            source_initial_capital=strategy["source_initial_capital"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(preset["backtest"]["venues"][market["venue"]]["starting_balance"], 50000)
        self.assertFalse(preset["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
