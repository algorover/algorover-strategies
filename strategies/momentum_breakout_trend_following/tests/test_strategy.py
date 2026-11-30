import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakout_trend_following import (
    MomentumBreakoutTrendFollowing,
    MomentumBreakoutTrendFollowingConfig,
)
from strategies.momentum_breakout_trend_following.strategy import (
    _PineAtr,
    _PineEma,
    _SignalState,
    _Stochastic,
)


class MomentumBreakoutTrendFollowingTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = MomentumBreakoutTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.reward_risk_ratio, 1.5)
        self.assertEqual(config.risk_percent, 1.0)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.stochastic_k_period, 8)
        self.assertEqual(config.stochastic_k_smoothing, 3)
        self.assertEqual(config.stochastic_d_smoothing, 3)
        self.assertEqual(
            (
                config.ema1_period,
                config.ema2_period,
                config.ema3_period,
                config.ema4_period,
            ),
            (25, 50, 100, 200),
        )

    def test_pine_ema_and_atr_use_sma_seeds(self):
        ema = _PineEma(period=3)
        atr = _PineAtr(period=3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertEqual(atr.update(12.0, 8.0, 9.0), 3.0)

    def test_stochastic_reports_crosses_after_both_lines_initialize(self):
        stochastic = _Stochastic(period_k=2, smooth_k=1, period_d=2)
        outputs = [
            stochastic.update(10.0, 0.0, 2.0),
            stochastic.update(10.0, 0.0, 2.0),
            stochastic.update(10.0, 0.0, 2.0),
            stochastic.update(10.0, 0.0, 8.0),
            stochastic.update(10.0, 0.0, 2.0),
        ]

        self.assertEqual(outputs[3][2:], (True, False))
        self.assertEqual(outputs[4][2:], (False, True))

    def test_combined_signals_keep_direction_and_previous_edge_stop(self):
        state = _SignalState(1.5, 2, 0.5, 2, 1, 2, (2, 3, 2, 3))
        closes = [
            98.590662118665,
            95.797455510061,
            97.00493129438,
            93.58442158772,
            93.871477622174,
            92.796988957475,
            89.260980355672,
            89.320466221188,
            85.620431488724,
            85.089596958023,
            81.64844034662,
            78.374144453371,
            77.770297966511,
            80.385114963887,
            77.375530653084,
            75.16144236994,
            76.180908149185,
            79.762579688841,
            80.379403277781,
            79.552847074987,
            83.362887919731,
        ]
        outputs = [state.update(close + 1.0, close - 1.0, close) for close in closes]

        first_short = outputs[3]
        first_long = outputs[20]
        self.assertIsNotNone(first_short)
        self.assertEqual(first_short.side, OrderSide.SELL)
        self.assertAlmostEqual(first_short.stop_price, closes[2] + 1.0)
        self.assertAlmostEqual(
            first_short.take_price,
            closes[3] - (first_short.stop_price - closes[3]) * 1.5,
        )
        self.assertIsNotNone(first_long)
        self.assertEqual(first_long.side, OrderSide.BUY)
        self.assertAlmostEqual(first_long.stop_price, closes[19] - 1.0)
        self.assertAlmostEqual(
            first_long.take_price,
            closes[20] + (closes[20] - first_long.stop_price) * 1.5,
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        config = MomentumBreakoutTrendFollowingConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 1440, config.ema4_period)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy("momentum_breakout_trend_following", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, MomentumBreakoutTrendFollowingConfig)
        self.assertIs(descriptor.strategy_cls, MomentumBreakoutTrendFollowing)


if __name__ == "__main__":
    unittest.main()
