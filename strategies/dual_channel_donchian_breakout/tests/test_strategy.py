import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_channel_donchian_breakout import DualChannelDonchianBreakout
from strategies.dual_channel_donchian_breakout import DualChannelDonchianBreakoutConfig
from strategies.dual_channel_donchian_breakout.strategy import breakout_action


class DualChannelDonchianBreakoutTest(unittest.TestCase):
    def test_source_defaults_are_representable(self) -> None:
        config = DualChannelDonchianBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            upper_period=20,
            lower_period=20,
            offset_bars=0,
            warmup_days=21,
        )

        self.assertEqual(config.upper_period, 20)
        self.assertEqual(config.lower_period, 20)
        self.assertEqual(config.offset_bars, 0)
        self.assertEqual(config.order_fraction, 0.01860175)

    def test_breakout_actions_match_source_boundaries(self) -> None:
        self.assertEqual(breakout_action(101.0, 100.0, 90.0), "buy")
        self.assertEqual(breakout_action(100.0, 100.0, 90.0), "buy")
        self.assertEqual(breakout_action(90.0, 100.0, 90.0), "close")
        self.assertEqual(breakout_action(89.0, 100.0, 90.0), "close")
        self.assertIsNone(breakout_action(95.0, 100.0, 90.0))
        self.assertEqual(breakout_action(100.0, 100.0, 100.0), "close")

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = DualChannelDonchianBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            upper_period=strategy["upper_period"],
            lower_period=strategy["lower_period"],
            offset_bars=strategy["offset_bars"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, max(config.upper_period, config.lower_period))

    def test_package_exports_and_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_channel_donchian_breakout", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualChannelDonchianBreakout)
        self.assertIs(descriptor.config_cls, DualChannelDonchianBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
