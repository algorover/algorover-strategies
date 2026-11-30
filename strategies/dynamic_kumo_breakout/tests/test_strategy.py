from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_kumo_breakout.strategy import DynamicKumoBreakoutConfig
from strategies.dynamic_kumo_breakout.strategy import _SignalState
from strategies.dynamic_kumo_breakout.strategy import crossover_signal


class CrossoverSignalTests(unittest.TestCase):
    def test_cloud_crossover_returns_long(self) -> None:
        self.assertEqual(
            crossover_signal(
                close=103.0,
                cloud_top=102.0,
                fast_sma=101.0,
                slow_sma=100.0,
                previous_close=99.0,
                previous_cloud_top=100.0,
                previous_fast_sma=100.0,
                previous_slow_sma=100.0,
            ),
            "LONG",
        )

    def test_sma_crossunder_returns_short(self) -> None:
        self.assertEqual(
            crossover_signal(
                close=100.0,
                cloud_top=102.0,
                fast_sma=99.0,
                slow_sma=100.0,
                previous_close=100.0,
                previous_cloud_top=102.0,
                previous_fast_sma=101.0,
                previous_slow_sma=100.0,
            ),
            "SHORT",
        )

    def test_short_has_priority_when_both_crossovers_occur(self) -> None:
        self.assertEqual(
            crossover_signal(
                close=103.0,
                cloud_top=102.0,
                fast_sma=99.0,
                slow_sma=100.0,
                previous_close=99.0,
                previous_cloud_top=100.0,
                previous_fast_sma=101.0,
                previous_slow_sma=100.0,
            ),
            "SHORT",
        )

    def test_touch_without_strict_break_returns_no_signal(self) -> None:
        self.assertIsNone(
            crossover_signal(
                close=102.0,
                cloud_top=102.0,
                fast_sma=100.0,
                slow_sma=100.0,
                previous_close=99.0,
                previous_cloud_top=100.0,
                previous_fast_sma=100.0,
                previous_slow_sma=100.0,
            )
        )


class SignalStateTests(unittest.TestCase):
    def test_source_defaults_warm_up_before_cloud_signal(self) -> None:
        state = _SignalState(9, 26, 52, 14, 28)
        for index in range(52):
            self.assertIsNone(state.update(100.0, 100.0, 100.0))
        self.assertEqual(state.update(110.0, 110.0, 110.0), "LONG")


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = DynamicKumoBreakoutConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.tenkan_period, 9)
        self.assertEqual(config.kijun_period, 26)
        self.assertEqual(config.senkou_b_period, 52)
        self.assertEqual(config.fast_sma_period, 14)
        self.assertEqual(config.slow_sma_period, 28)
        self.assertEqual(config.stop_loss_pct, 5.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DynamicKumoBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            tenkan_period=strategy["tenkan_period"],
            kijun_period=strategy["kijun_period"],
            senkou_b_period=strategy["senkou_b_period"],
            fast_sma_period=strategy["fast_sma_period"],
            slow_sma_period=strategy["slow_sma_period"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days * 24, config.senkou_b_period)


if __name__ == "__main__":
    unittest.main()
