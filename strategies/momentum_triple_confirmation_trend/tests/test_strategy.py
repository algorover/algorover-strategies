import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_triple_confirmation_trend import (
    MomentumTripleConfirmationTrend,
    MomentumTripleConfirmationTrendConfig,
)
from strategies.momentum_triple_confirmation_trend.strategy import _SignalState


class MomentumTripleConfirmationTrendTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = MomentumTripleConfirmationTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )
        strategy = MomentumTripleConfirmationTrend(config)

        self.assertEqual(strategy.config.momentum_length, 10)
        self.assertEqual(strategy.config.momentum_rsi_limit, 60.0)
        self.assertEqual(strategy.config.supertrend_atr_period, 10)
        self.assertEqual(strategy.config.supertrend_factor, 3.0)
        self.assertEqual(strategy.config.ema_period, 12)
        self.assertEqual(strategy.config.ema_trail_percent, 1.0)
        self.assertEqual(strategy.config.order_fraction, 0.5)
        self.assertEqual(strategy.config.trade_direction, "BOTH")
        self.assertTrue(strategy.config.use_dynamic_exit)
        self.assertFalse(strategy.config.use_static_exit)
        self.assertEqual(strategy.config.static_stop_loss_percent, 5.0)
        self.assertEqual(strategy.config.static_take_profit_percent, 10.0)

    def test_signal_state_requires_all_three_confirmations(self):
        state = _SignalState(
            momentum_length=2,
            momentum_rsi_limit=60.0,
            supertrend_atr_period=2,
            supertrend_factor=1.0,
            ema_period=2,
            ema_trail_percent=1.0,
        )
        bars = [
            (10.5, 9.5, 10.0),
            (9.5, 8.5, 9.0),
            (8.5, 7.5, 8.0),
            (9.5, 8.5, 9.0),
            (11.5, 10.5, 11.0),
            (14.5, 13.5, 14.0),
        ]

        outputs = [state.update(*bar) for bar in bars]

        self.assertFalse(any(result[0] for result in outputs[:4]))
        self.assertTrue(outputs[-2][0])
        self.assertTrue(outputs[-1][0])
        self.assertFalse(outputs[-1][1])
        self.assertEqual(outputs[-1][3], -1)
        self.assertGreater(outputs[-1][4], 60.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = MomentumTripleConfirmationTrendConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        required_bars = 2 * strategy_config.momentum_length + 1
        self.assertGreaterEqual(strategy_config.warmup_days, required_bars)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy("momentum_triple_confirmation_trend", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, MomentumTripleConfirmationTrendConfig)
        self.assertIs(descriptor.strategy_cls, MomentumTripleConfirmationTrend)


if __name__ == "__main__":
    unittest.main()
