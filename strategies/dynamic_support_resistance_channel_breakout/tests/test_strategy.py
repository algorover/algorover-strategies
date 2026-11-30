from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_support_resistance_channel_breakout.strategy import DynamicSupportResistanceChannelBreakout
from strategies.dynamic_support_resistance_channel_breakout.strategy import DynamicSupportResistanceChannelBreakoutConfig
from strategies.dynamic_support_resistance_channel_breakout.strategy import SupportResistanceBreakoutState


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SourceSemanticsTests(unittest.TestCase):
    def test_explicit_config_construction_preserves_source_defaults(self) -> None:
        config = DynamicSupportResistanceChannelBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.left_bars, 15)
        self.assertEqual(config.right_bars, 15)
        self.assertEqual(config.volume_threshold, 20.0)
        self.assertEqual(config.stop_loss_pct, 10.0)

    def test_delayed_resistance_break_enters_long(self) -> None:
        state = SupportResistanceBreakoutState(1, 1, -1.0)
        for index in range(1, 11):
            state.update(high=float(index), low=float(index - 1), close=float(index), volume=100.0)

        state.update(high=10.0, low=8.0, close=9.0, volume=100.0)
        state.update(high=20.0, low=9.0, close=15.0, volume=100.0)
        before_confirmation = state.update(high=11.0, low=8.0, close=10.0, volume=100.0)
        decision = state.update(high=25.0, low=21.0, close=24.0, volume=100.0)

        self.assertEqual(before_confirmation.side, 0)
        self.assertEqual(state.resistance, 20.0)
        self.assertEqual(decision.side, 1)

    def test_delayed_support_break_enters_short(self) -> None:
        state = SupportResistanceBreakoutState(1, 1, -1.0)
        for index in range(1, 11):
            state.update(high=float(index + 2), low=float(index), close=float(index + 1), volume=100.0)

        state.update(high=12.0, low=10.0, close=11.0, volume=100.0)
        state.update(high=11.0, low=5.0, close=8.0, volume=100.0)
        before_confirmation = state.update(high=13.0, low=9.0, close=10.0, volume=100.0)
        decision = state.update(high=4.0, low=3.0, close=3.5, volume=100.0)

        self.assertEqual(before_confirmation.side, 0)
        self.assertEqual(state.support, 5.0)
        self.assertEqual(decision.side, -1)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicSupportResistanceChannelBreakoutConfig.parse(json.dumps(strategy_values))

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 48, config.left_bars + config.right_bars + 2)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_values["bar_type"])

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy("dynamic_support_resistance_channel_breakout")

        self.assertIs(resolved.strategy_cls, DynamicSupportResistanceChannelBreakout)
        self.assertIs(resolved.config_cls, DynamicSupportResistanceChannelBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
