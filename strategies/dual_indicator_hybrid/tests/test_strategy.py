from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_indicator_hybrid import DualIndicatorHybrid
from strategies.dual_indicator_hybrid import DualIndicatorHybridConfig
from strategies.dual_indicator_hybrid.strategy import advance_condition
from strategies.dual_indicator_hybrid.strategy import hybrid_trend_direction


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> DualIndicatorHybridConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "fast_ema_period": 26,
        "medium_ema_period": 50,
        "trend_ma_period": 200,
        "trend_ma_type": "sma",
        "channel_range_length": 0.618,
        "stop_loss_enabled": False,
        "stop_loss_pct": 2.618,
        "position_type": "both",
        "strategy_type": "strategy_2",
        "loss_exit_pct": 10.0,
        "initial_capital": 100.0,
        "order_fraction": 1.0,
        "max_total_exposure_fraction": 1.0,
        "warmup_days": 9,
    }
    values.update(overrides)
    return DualIndicatorHybridConfig(**values)


class DualIndicatorHybridTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        strategy = DualIndicatorHybrid(make_config())
        self.assertEqual(strategy.config.fast_ema_period, 26)
        self.assertEqual(strategy.config.medium_ema_period, 50)
        self.assertEqual(strategy.config.trend_ma_period, 200)
        self.assertAlmostEqual(float(strategy.config.channel_range_length), 0.618)
        self.assertFalse(strategy.config.stop_loss_enabled)
        self.assertAlmostEqual(float(strategy.config.stop_loss_pct), 2.618)
        self.assertEqual(strategy.config.position_type, "both")
        self.assertEqual(strategy.config.strategy_type, "strategy_2")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualIndicatorHybridConfig(**strategy_values)
        strategy = DualIndicatorHybrid(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertIsInstance(strategy, DualIndicatorHybrid)
        self.assertGreaterEqual(
            config.warmup_days * 24,
            config.trend_ma_period + 1,
        )

    def test_strategy_two_requires_direction_agreement_outside_channel(self) -> None:
        self.assertEqual(
            hybrid_trend_direction(
                open_price=110.0,
                close_price=111.0,
                fast_ema=108.0,
                medium_ema=106.0,
                trend_ma=100.0,
                atr=2.0,
                channel_range_length=0.618,
                strategy_type="strategy_2",
            ),
            1,
        )
        self.assertEqual(
            hybrid_trend_direction(
                open_price=100.5,
                close_price=100.8,
                fast_ema=108.0,
                medium_ema=106.0,
                trend_ma=100.0,
                atr=2.0,
                channel_range_length=0.618,
                strategy_type="strategy_2",
            ),
            0,
        )
        self.assertEqual(
            hybrid_trend_direction(
                open_price=90.0,
                close_price=89.0,
                fast_ema=92.0,
                medium_ema=94.0,
                trend_ma=100.0,
                atr=2.0,
                channel_range_length=0.618,
                strategy_type="strategy_2",
            ),
            -1,
        )

    def test_strategy_one_preserves_additional_trend_average_gate(self) -> None:
        direction = hybrid_trend_direction(
            open_price=110.0,
            close_price=111.0,
            fast_ema=108.0,
            medium_ema=106.0,
            trend_ma=107.0,
            atr=2.0,
            channel_range_length=0.618,
            strategy_type="strategy_1",
        )
        self.assertEqual(direction, 0)

    def test_condition_enters_and_exits_with_source_precedence(self) -> None:
        entered = advance_condition(
            previous_condition=0,
            trend_direction=1,
            fast_ema=105.0,
            medium_ema=100.0,
            position_type="both",
            stop_loss_enabled=False,
            stop_loss_pct=2.618,
            stop_price=None,
            open_price=109.0,
            high_price=111.0,
            low_price=108.0,
            close_price=110.0,
        )
        self.assertEqual(entered.condition, 1)
        self.assertEqual(entered.action, "enter_long")
        self.assertAlmostEqual(entered.stop_price or 0.0, 110.0 * 0.97382)

        exited = advance_condition(
            previous_condition=1,
            trend_direction=0,
            fast_ema=105.0,
            medium_ema=100.0,
            position_type="both",
            stop_loss_enabled=False,
            stop_loss_pct=2.618,
            stop_price=entered.stop_price,
            open_price=105.0,
            high_price=106.0,
            low_price=104.0,
            close_price=105.0,
        )
        self.assertEqual(exited.condition, 0)
        self.assertEqual(exited.action, "exit")

    def test_reversal_latches_new_condition_while_closing_old_side(self) -> None:
        decision = advance_condition(
            previous_condition=-1,
            trend_direction=1,
            fast_ema=105.0,
            medium_ema=100.0,
            position_type="both",
            stop_loss_enabled=False,
            stop_loss_pct=2.618,
            stop_price=103.0,
            open_price=109.0,
            high_price=111.0,
            low_price=108.0,
            close_price=110.0,
        )
        self.assertEqual(decision.condition, 1)
        self.assertEqual(decision.action, "exit")

    def test_optional_stop_uses_entry_close_percentage(self) -> None:
        decision = advance_condition(
            previous_condition=1,
            trend_direction=1,
            fast_ema=105.0,
            medium_ema=100.0,
            position_type="both",
            stop_loss_enabled=True,
            stop_loss_pct=2.618,
            stop_price=97.382,
            open_price=100.0,
            high_price=101.0,
            low_price=97.0,
            close_price=99.0,
        )
        self.assertEqual(decision.condition, 0)
        self.assertEqual(decision.action, "exit")
        self.assertIsNone(decision.stop_price)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(fast_ema_period=50, medium_ema_period=50))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(trend_ma_type="wma"))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(position_type="invalid"))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(strategy_type="invalid"))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(loss_exit_pct=0.0))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(stop_loss_pct=0.05))
        with self.assertRaises(ValueError):
            DualIndicatorHybrid(make_config(warmup_days=8))


if __name__ == "__main__":
    unittest.main()
