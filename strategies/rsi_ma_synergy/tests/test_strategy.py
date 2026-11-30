from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ma_synergy.strategy import RsiMaSynergyConfig
from strategies.rsi_ma_synergy.strategy import RsiMaSynergyStrategy
from strategies.rsi_ma_synergy.strategy import crossed_above
from strategies.rsi_ma_synergy.strategy import crossed_below
from strategies.rsi_ma_synergy.strategy import entry_signals
from strategies.rsi_ma_synergy.strategy import protective_exit_touched
from strategies.rsi_ma_synergy.strategy import protective_prices
from strategies.rsi_ma_synergy.strategy import reverse_exit_signal


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_source_defaults_are_representable(self) -> None:
        config = RsiMaSynergyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            length_rsi=14,
            fast_ma_length=9,
            slow_ma_length=21,
            use_stop_loss_take_profit=True,
            stop_loss_percent=2.0,
            take_profit_percent=4.0,
            use_volume_filter=False,
            volume_threshold=50000.0,
            use_volatility_filter=False,
            atr_length=14,
            volatility_threshold=1.5,
        )
        self.assertLess(config.fast_ma_length, config.slow_ma_length)
        self.assertTrue(config.use_stop_loss_take_profit)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = RsiMaSynergyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, market["instrument_id"])
        self.assertEqual(config.bar_type, market["bar_type"])
        self.assertLess(config.fast_ma_length, config.slow_ma_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_ma_length)


class SourceSignalTest(unittest.TestCase):
    def test_crosses_include_equality_on_previous_bar(self) -> None:
        self.assertTrue(crossed_above(100.0, 100.0, 101.0, 100.0))
        self.assertTrue(crossed_below(100.0, 100.0, 99.0, 100.0))
        self.assertFalse(crossed_above(99.0, 100.0, 99.5, 100.0))

    def test_source_rsi_direction_and_disabled_filters(self) -> None:
        long_signal, short_signal = entry_signals(
            cross_up=True,
            cross_down=False,
            rsi=49.9,
            volume=0.0,
            atr=None,
            use_volume_filter=False,
            volume_threshold=50000.0,
            use_volatility_filter=False,
            volatility_threshold=1.5,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

    def test_enabled_filters_use_strict_thresholds(self) -> None:
        signals = entry_signals(
            cross_up=False,
            cross_down=True,
            rsi=50.1,
            volume=50000.0,
            atr=1.5,
            use_volume_filter=True,
            volume_threshold=50000.0,
            use_volatility_filter=True,
            volatility_threshold=1.5,
        )
        self.assertEqual(signals, (False, False))

    def test_reverse_exits_preserve_source_direction(self) -> None:
        self.assertTrue(reverse_exit_signal(side=1, cross_up=False, cross_down=True, rsi=40.0))
        self.assertTrue(reverse_exit_signal(side=-1, cross_up=False, cross_down=False, rsi=49.0))
        self.assertFalse(reverse_exit_signal(side=1, cross_up=False, cross_down=False, rsi=50.0))

    def test_protection_is_anchored_to_signal_close(self) -> None:
        self.assertEqual(
            protective_prices(
                side=1,
                signal_close=100.0,
                stop_loss_percent=2.0,
                take_profit_percent=4.0,
            ),
            (98.0, 104.0),
        )
        self.assertTrue(
            protective_exit_touched(
                side=-1,
                high=102.0,
                low=99.0,
                stop_price=102.0,
                target_price=96.0,
            )
        )


class DiscoveryTest(unittest.TestCase):
    def test_strategy_resolves_by_package_name(self) -> None:
        resolved = resolve_strategy("rsi_ma_synergy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.config_cls, RsiMaSynergyConfig)
        self.assertIs(resolved.strategy_cls, RsiMaSynergyStrategy)


if __name__ == "__main__":
    unittest.main()
