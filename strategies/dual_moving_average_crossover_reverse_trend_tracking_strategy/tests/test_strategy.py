import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dual_moving_average_crossover_reverse_trend_tracking_strategy import (
    DualMovingAverageCrossoverReverseTrendTrackingStrategy,
)
from strategies.dual_moving_average_crossover_reverse_trend_tracking_strategy import (
    DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig,
)
from strategies.dual_moving_average_crossover_reverse_trend_tracking_strategy.strategy import (
    _combined_position,
)
from strategies.dual_moving_average_crossover_reverse_trend_tracking_strategy.strategy import (
    _ma_cross_position,
)
from strategies.dual_moving_average_crossover_reverse_trend_tracking_strategy.strategy import (
    _reversal_position,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class DualMovingAverageCrossoverReverseTrendTrackingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL",
            ),
            stochastic_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            ma_length=10,
            ema_length=10,
            reverse_trading=False,
        )

        strategy = DualMovingAverageCrossoverReverseTrendTrackingStrategy(config)

        self.assertEqual(strategy.config.stochastic_length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.level, 50.0)
        self.assertEqual(strategy.config.ma_length, 10)
        self.assertEqual(strategy.config.ema_length, 10)
        self.assertFalse(strategy.config.reverse_trading)

    def test_reversal_position_preserves_source_direction_and_state(self) -> None:
        self.assertEqual(_reversal_position(1, 2, 3, 60, 70, 50, 0), 1)
        self.assertEqual(_reversal_position(3, 2, 1, 40, 30, 50, 0), -1)
        self.assertEqual(_reversal_position(1, 2, 1, 60, 70, 50, -1), -1)

    def test_ma_position_uses_ema_of_sma_direction(self) -> None:
        self.assertEqual(_ma_cross_position(101, 100, 0), 1)
        self.assertEqual(_ma_cross_position(99, 100, 0), -1)
        self.assertEqual(_ma_cross_position(100, 100, -1), -1)

    def test_combination_requires_agreement_and_optionally_reverses(self) -> None:
        self.assertEqual(_combined_position(1, 1, False), 1)
        self.assertEqual(_combined_position(-1, -1, False), -1)
        self.assertEqual(_combined_position(1, -1, False), 0)
        self.assertEqual(_combined_position(1, 1, True), -1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            stochastic_length=strategy_data["stochastic_length"],
            k_smoothing=strategy_data["k_smoothing"],
            d_length=strategy_data["d_length"],
            level=strategy_data["level"],
            ma_length=strategy_data["ma_length"],
            ema_length=strategy_data["ema_length"],
            reverse_trading=strategy_data["reverse_trading"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertGreater(config.stochastic_length, 0)
        self.assertGreater(config.ma_length, 0)
        self.assertGreater(config.ema_length, 0)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            strategy_data["instrument_id"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_reverse_trend_tracking_strategy",
        )

        self.assertIs(
            descriptor.strategy_cls,
            DualMovingAverageCrossoverReverseTrendTrackingStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig,
        )


if __name__ == "__main__":
    unittest.main()
