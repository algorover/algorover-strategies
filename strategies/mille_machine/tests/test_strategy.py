import json
import random
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.mille_machine import MilleMachine, MilleMachineConfig
from strategies.mille_machine.strategy import _SignalState, _stop_fraction


class MilleMachineTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MilleMachineConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            risk_fraction=0.01,
            atr_multiplier=2.0,
            baseline_length=50,
            entry_length=46,
            trail_long_length=5,
            trail_short_length=2,
            warmup_days=14,
        )
        strategy = MilleMachine(config)
        self.assertEqual(strategy.config.entry_length, 46)
        self.assertEqual(strategy.config.atr_multiplier, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MilleMachineConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{key: value for key, value in strategy_data.items() if key not in {"instrument_id", "bar_type"}},
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_stop_fraction_matches_pine_expression(self):
        self.assertAlmostEqual(_stop_fraction(100.0, 5.0, 2.0), 1.0 - 100.0 / 110.0)

    def test_trailing_stop_only_ratchets_toward_market(self):
        long_stop = MilleMachine._candidate_stop(OrderSide.BUY, 90.0, 0.1, 105.0)
        short_stop = MilleMachine._candidate_stop(OrderSide.SELL, 110.0, 0.1, 95.0)
        self.assertEqual(long_stop, 94.5)
        self.assertAlmostEqual(short_stop, 104.5)
        self.assertEqual(MilleMachine._candidate_stop(OrderSide.BUY, 90.0, 0.1, 80.0), 90.0)

    def test_signal_state_emits_both_directions_on_trends(self):
        state = _SignalState(3, 4, 2, 2)
        long_seen = short_seen = False
        generator = random.Random(0)
        close = 100.0
        closes = []
        for index in range(200):
            drift = 0.3 if index < 100 else -0.3
            close += drift + generator.uniform(-1.2, 1.2)
            closes.append(close)
        for close in closes:
            long_signal, short_signal, _, _, _ = state.update(close + 1, close - 1, close)
            long_seen = long_seen or long_signal
            short_seen = short_seen or short_signal
        self.assertTrue(long_seen)
        self.assertTrue(short_seen)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("mille_machine", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MilleMachine)
        self.assertIs(descriptor.config_cls, MilleMachineConfig)


if __name__ == "__main__":
    unittest.main()
