from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.test_kit.stubs.data import TestDataStubs
from nautilus_trader.trading.strategy import Strategy

import strategies.trade01_high_low_channel_ma as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.trade01_high_low_channel_ma.strategy import Trade01HighLowChannelMa
from strategies.trade01_high_low_channel_ma.strategy import Trade01HighLowChannelMaConfig
from strategies.trade01_high_low_channel_ma.strategy import entry_signal
from strategies.trade01_high_low_channel_ma.strategy import exit_signal
from strategies.trade01_high_low_channel_ma.strategy import next_ema
from strategies.trade01_high_low_channel_ma.strategy import trailing_level


class Trade01HighLowChannelMaTests(unittest.TestCase):
    def test_config_uses_fmz_source_defaults(self):
        config = Trade01HighLowChannelMaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.channel_length, 260)
        self.assertEqual(config.ema_period, 240)
        self.assertEqual(config.allocation_percent, 5.0)
        self.assertEqual(config.trailing_permille, 60.0)

    def test_strategy_does_not_shadow_the_nautilus_stop_hook(self):
        strategy = Trade01HighLowChannelMa(
            Trade01HighLowChannelMaConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str(
                    "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                ),
            ),
        )

        self.assertTrue(callable(strategy._stop))

    def test_entry_signal_preserves_both_source_directions(self):
        self.assertEqual(
            entry_signal(
                previous_close=110.0,
                ema=100.0,
                previous_up_band=True,
                previous_down_band=False,
                previous_up_channel=105.0,
                previous_low_channel=95.0,
            ),
            (True, False),
        )
        self.assertEqual(
            entry_signal(
                previous_close=90.0,
                ema=100.0,
                previous_up_band=False,
                previous_down_band=True,
                previous_up_channel=105.0,
                previous_low_channel=95.0,
            ),
            (False, True),
        )

    def test_ema_and_adaptive_trailing_stop_match_source_math(self):
        self.assertEqual(next_ema(None, 100.0, 240), 100.0)
        self.assertAlmostEqual(next_ema(100.0, 124.0, 240), 100.0 + 48.0 / 241.0)
        self.assertEqual(
            trailing_level(
                side=1,
                previous_extreme=95.0,
                bar_open=100.0,
                bar_high=108.0,
                bar_low=98.0,
                trailing_permille=60.0,
                multiplier=0.9,
            ),
            (98.0, 92.6),
        )
        self.assertEqual(
            trailing_level(
                side=-1,
                previous_extreme=110.0,
                bar_open=100.0,
                bar_high=106.0,
                bar_low=96.0,
                trailing_permille=60.0,
                multiplier=0.5,
            ),
            (106.0, 109.0),
        )

    def test_exit_requires_a_cross_in_the_source_direction(self):
        self.assertTrue(
            exit_signal(
                side=1,
                close=94.0,
                previous_close=100.0,
                stop=95.0,
                previous_stop=96.0,
            ),
        )
        self.assertTrue(
            exit_signal(
                side=-1,
                close=106.0,
                previous_close=100.0,
                stop=105.0,
                previous_stop=104.0,
            ),
        )

    def test_signal_state_handles_uninitialized_and_ready_values(self):
        strategy = Trade01HighLowChannelMa(
            Trade01HighLowChannelMaConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str(
                    "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                ),
                channel_length=1,
                ema_period=1,
            ),
        )

        self.assertEqual(
            strategy._update_signal(TestDataStubs.bar_5decimal(ts_event=1)),
            (False, False),
        )
        self.assertEqual(
            strategy._update_signal(TestDataStubs.bar_5decimal(ts_event=2)),
            (False, False),
        )
        self.assertIsNotNone(strategy._previous_up_channel)
        self.assertIsNotNone(strategy._previous_low_channel)
        self.assertEqual(
            strategy._update_signal(TestDataStubs.bar_5decimal(ts_event=3)),
            (False, False),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = Trade01HighLowChannelMaConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            channel_length=strategy["channel_length"],
            ema_period=strategy["ema_period"],
            allocation_percent=strategy["allocation_percent"],
            trailing_permille=strategy["trailing_permille"],
            trade_size=strategy["trade_size"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 24, max(config.channel_length, config.ema_period))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [Trade01HighLowChannelMaConfig])
        self.assertEqual(strategies, [Trade01HighLowChannelMa])

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("trade01_high_low_channel_ma", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, Trade01HighLowChannelMa)
        self.assertIs(descriptor.config_cls, Trade01HighLowChannelMaConfig)


if __name__ == "__main__":
    unittest.main()
