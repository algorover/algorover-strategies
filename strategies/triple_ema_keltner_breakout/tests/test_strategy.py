import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_ema_keltner_breakout import (
    TripleEmaKeltnerBreakout,
    TripleEmaKeltnerBreakoutConfig,
)
from strategies.triple_ema_keltner_breakout.strategy import (
    KeltnerChannelState,
    TripleEmaState,
    breakout_direction,
)


class SignalHelperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TripleEmaKeltnerBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            use_true_range=True,
            length=20,
            multiplier=2.618,
            trade_size=1.0,
            warmup_days=3,
        )
        strategy = TripleEmaKeltnerBreakout(config)
        self.assertTrue(strategy.config.use_true_range)
        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.multiplier, 2.618)

    def test_triple_ema_applies_three_sequential_stages(self):
        state = TripleEmaState(2)
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(3.0))
        self.assertIsNone(state.update(5.0))
        self.assertAlmostEqual(state.update(7.0), 4.0)

    def test_channel_uses_true_range_and_source_formula(self):
        state = KeltnerChannelState(1, 2.0, True)
        self.assertEqual(state.update(10.0, 8.0, 9.0), (14.0, 4.0, 9.0))
        upper, lower, middle = state.update(13.0, 12.0, 12.5)
        self.assertEqual((upper, lower, middle), (21.0, 4.0, 12.5))

    def test_channel_can_use_bar_range(self):
        state = KeltnerChannelState(1, 2.0, False)
        state.update(10.0, 8.0, 9.0)
        self.assertEqual(state.update(13.0, 12.0, 12.5), (15.0, 10.0, 12.5))

    def test_breakout_direction_preserves_both_sides(self):
        self.assertEqual(breakout_direction(11.0, 10.0, 5.0), 1)
        self.assertEqual(breakout_direction(4.0, 10.0, 5.0), -1)
        self.assertEqual(breakout_direction(7.0, 10.0, 5.0), 0)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = TripleEmaKeltnerBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days) * 24, 58)
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_strategy_pair(self):
        import strategies.triple_ema_keltner_breakout as package

        self.assertEqual(
            package.__all__,
            ["TripleEmaKeltnerBreakout", "TripleEmaKeltnerBreakoutConfig"],
        )

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("triple_ema_keltner_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, TripleEmaKeltnerBreakout)
        self.assertIs(descriptor.config_cls, TripleEmaKeltnerBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
