import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cycle_reversal_trend_following_after_pullback import (
    CycleReversalTrendFollowingAfterPullback,
)
from strategies.cycle_reversal_trend_following_after_pullback import (
    CycleReversalTrendFollowingAfterPullbackConfig,
)
from strategies.cycle_reversal_trend_following_after_pullback.strategy import _DpoState
from strategies.cycle_reversal_trend_following_after_pullback.strategy import _Reversal123State


class CycleReversalTrendFollowingAfterPullbackTests(unittest.TestCase):
    def make_strategy(
        self,
        reverse: bool = False,
    ) -> CycleReversalTrendFollowingAfterPullback:
        config = CycleReversalTrendFollowingAfterPullbackConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            reverse=reverse,
        )
        return CycleReversalTrendFollowingAfterPullback(config)

    def test_fmz_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.stoch_length, 14)
        self.assertEqual(strategy.config.stoch_k_smoothing, 1)
        self.assertEqual(strategy.config.stoch_d_length, 3)
        self.assertEqual(strategy.config.stoch_level, 50.0)
        self.assertEqual(strategy.config.dpo_length, 14)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_state_is_sticky_and_matches_pine_conditions(self) -> None:
        state = _Reversal123State(level=50.0)
        state.update(90.0, 60.0, 70.0)
        state.update(100.0, 60.0, 70.0)
        self.assertEqual(state.update(105.0, 60.0, 70.0), 1)
        self.assertEqual(state.update(96.0, 55.0, 65.0), 1)

        state.reset()
        state.update(100.0, 40.0, 30.0)
        state.update(90.0, 40.0, 30.0)
        self.assertEqual(state.update(85.0, 40.0, 30.0), -1)

    def test_reversal_state_retains_closes_before_stochastic_is_ready(self) -> None:
        state = _Reversal123State(level=50.0)
        state.update(90.0, None, None)
        state.update(100.0, None, None)
        self.assertEqual(state.update(105.0, 60.0, 70.0), 1)

    def test_dpo_state_uses_sma_sign_and_preserves_zero_difference(self) -> None:
        state = _DpoState(length=3)
        self.assertEqual(state.update(1.0), 0)
        self.assertEqual(state.update(2.0), 0)
        self.assertEqual(state.update(3.0), 1)
        self.assertEqual(state.update(2.5), 1)
        self.assertEqual(state.update(1.0), -1)

    def test_combined_signal_requires_agreement_and_honors_reverse(self) -> None:
        strategy = self.make_strategy()
        strategy._reversal.position = 1
        strategy._dpo.position = -1
        self.assertEqual(strategy._combined_signal(), 0)
        strategy._dpo.position = 1
        self.assertEqual(strategy._combined_signal(), 1)

        reversed_strategy = self.make_strategy(reverse=True)
        reversed_strategy._reversal.position = -1
        reversed_strategy._dpo.position = -1
        self.assertEqual(reversed_strategy._combined_signal(), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = CycleReversalTrendFollowingAfterPullbackConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            stoch_length=strategy_config["stoch_length"],
            stoch_k_smoothing=strategy_config["stoch_k_smoothing"],
            stoch_d_length=strategy_config["stoch_d_length"],
            stoch_level=strategy_config["stoch_level"],
            dpo_length=strategy_config["dpo_length"],
            reverse=strategy_config["reverse"],
            order_fraction=strategy_config["order_fraction"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
