import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_factor_cycle_trading_strategy import DualFactorCycleTradingStrategy
from strategies.dual_factor_cycle_trading_strategy import DualFactorCycleTradingStrategyConfig
from strategies.dual_factor_cycle_trading_strategy.strategy import cueing_state
from strategies.dual_factor_cycle_trading_strategy.strategy import reversal123_state


class DualFactorCycleTradingStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = DualFactorCycleTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stochastic_length=14,
            stochastic_k_smoothing=1,
            stochastic_d_length=3,
            stochastic_level=50.0,
            to_line_from_line=True,
            trade_reverse=False,
        )
        DualFactorCycleTradingStrategy(config)

    def test_reversal_state_preserves_and_changes_direction(self):
        self.assertEqual(
            reversal123_state((10.0, 11.0, 12.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((12.0, 11.0, 10.0), fast=40.0, slow=30.0, level=50.0, previous=1),
            -1,
        )
        self.assertEqual(
            reversal123_state((10.0, 10.0, 10.0), fast=50.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_weekly_cueing_modes_match_source_branches(self):
        self.assertEqual(
            cueing_state(
                high=89.0,
                low=80.0,
                previous_week_high=110.0,
                previous_week_low=90.0,
                to_line_from_line=True,
                previous=1,
            ),
            -1,
        )
        self.assertEqual(
            cueing_state(
                high=111.0,
                low=100.0,
                previous_week_high=110.0,
                previous_week_low=90.0,
                to_line_from_line=False,
                previous=-1,
            ),
            1,
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualFactorCycleTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            stochastic_length=strategy["stochastic_length"],
            stochastic_k_smoothing=strategy["stochastic_k_smoothing"],
            stochastic_d_length=strategy["stochastic_d_length"],
            stochastic_level=strategy["stochastic_level"],
            to_line_from_line=strategy["to_line_from_line"],
            trade_reverse=strategy["trade_reverse"],
            **{key: strategy[key] for key in (
                "stop_loss_pct", "initial_capital", "leverage", "order_fraction",
                "max_equivalent_leverage", "max_total_exposure_fraction",
            )},
            warmup_days=strategy["warmup_days"],
        )
        DualFactorCycleTradingStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
