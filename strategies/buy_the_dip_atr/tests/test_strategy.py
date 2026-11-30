import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.buy_the_dip_atr import BuyTheDipAtr
from strategies.buy_the_dip_atr import BuyTheDipAtrConfig


class BuyTheDipAtrTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return BuyTheDipAtr(BuyTheDipAtrConfig(**values))

    def test_fmz_defaults_construct_explicitly(self):
        strategy = self.make_strategy(
            atr_period=15,
            stop_atr_multiple=2.0,
            take_profit_atr_multiple=1.0,
            channel_length=7,
        )
        self.assertEqual(strategy.config.atr_period, 15)
        self.assertEqual(strategy.config.stop_atr_multiple, 2.0)
        self.assertEqual(strategy.config.take_profit_atr_multiple, 1.0)
        self.assertEqual(strategy.config.channel_length, 7)

    def test_signal_uses_only_preceding_channel_lows(self):
        strategy = self.make_strategy(atr_period=2, channel_length=3)
        for low, close in [(10.0, 11.0), (9.0, 10.0), (8.0, 9.0)]:
            signal, _ = strategy._advance_values(high=12.0, low=low, close=close)
            self.assertFalse(signal)
        signal, _ = strategy._advance_values(high=9.0, low=6.0, close=7.0)
        self.assertTrue(signal)

    def test_atr_return_is_shifted_by_one_bar(self):
        strategy = self.make_strategy(atr_period=2, channel_length=2)
        strategy._advance_values(high=11.0, low=9.0, close=10.0)
        _, first = strategy._advance_values(high=13.0, low=10.0, close=12.0)
        _, second = strategy._advance_values(high=14.0, low=11.0, close=13.0)
        _, shifted = strategy._advance_values(high=15.0, low=12.0, close=14.0)
        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertEqual(shifted, 3.0)

    def test_fixed_bracket_closes_at_either_boundary(self):
        strategy = self.make_strategy()
        strategy._pending_bracket = (96.0, 102.0)
        strategy._activate_pending_bracket()
        self.assertFalse(strategy._bracket_hit(high=101.0, low=97.0))
        self.assertTrue(strategy._bracket_hit(high=102.0, low=97.0))
        self.assertTrue(strategy._bracket_hit(high=101.0, low=96.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = BuyTheDipAtrConfig(
            **strategy_data,
        )
        self.assertGreaterEqual(config.warmup_days, max(config.atr_period, config.channel_length))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("buy_the_dip_atr", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, BuyTheDipAtr)
        self.assertIs(descriptor.config_cls, BuyTheDipAtrConfig)


if __name__ == "__main__":
    unittest.main()
