from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trama_dual_moving_average_crossover.strategy import TramaDualMovingAverageCrossoverConfig
from strategies.trama_dual_moving_average_crossover.strategy import TramaDualSignal
from strategies.trama_dual_moving_average_crossover.strategy import protected_exit_reason


class TramaDualSignalTest(unittest.TestCase):
    def test_source_defaults_are_constructible(self) -> None:
        config = TramaDualMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=4,
            slow_period=28,
            trama_length=1.5,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            warmup_days=35,
        )
        self.assertEqual(config.fast_period, 4)
        self.assertEqual(config.slow_period, 28)
        self.assertEqual(config.trama_length, 1.5)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertEqual(config.stop_loss_pct, 1.0)

    def test_trama_crossings_follow_recursive_filter(self) -> None:
        signal = TramaDualSignal(fast_period=2, slow_period=4, trama_length=1.5)
        self.assertEqual(signal.update(10.0), [])
        self.assertEqual(signal.update(9.0), [("SHORT", "TRAMA")])
        self.assertEqual(signal.update(11.0), [("LONG", "TRAMA")])

    def test_sma_command_precedes_trama_command(self) -> None:
        signal = TramaDualSignal(fast_period=2, slow_period=3, trama_length=1.5)
        for close in [3.0, 2.0, 1.0]:
            signal.update(close)
        commands = signal.update(4.0)
        self.assertEqual(commands, [("LONG", "SMA"), ("LONG", "TRAMA")])

    def test_rejects_invalid_period_relationship(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_period must be less than slow_period"):
            TramaDualSignal(fast_period=28, slow_period=4, trama_length=1.5)

    def test_protection_uses_long_and_short_percentage_levels(self) -> None:
        self.assertEqual(
            protected_exit_reason(
                is_long=True,
                entry_price=100.0,
                high=101.0,
                low=99.0,
                take_profit_pct=2.0,
                stop_loss_pct=1.0,
            ),
            "STOP",
        )
        self.assertEqual(
            protected_exit_reason(
                is_long=False,
                entry_price=100.0,
                high=100.5,
                low=98.0,
                take_profit_pct=2.0,
                stop_loss_pct=1.0,
            ),
            "TAKE_PROFIT",
        )


class RecommendedPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = TramaDualMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            trama_length=strategy["trama_length"],
            take_profit_pct=strategy["take_profit_pct"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period)


if __name__ == "__main__":
    unittest.main()
