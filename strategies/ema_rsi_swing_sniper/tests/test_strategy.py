from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_swing_sniper.strategy import EmaRsiSwingSignal
from strategies.ema_rsi_swing_sniper.strategy import EmaRsiSwingSniperConfig
from strategies.ema_rsi_swing_sniper.strategy import protective_exit


class EmaRsiSwingSignalTest(unittest.TestCase):
    def test_source_crosses_preserve_long_entry_and_exit_direction(self) -> None:
        signal = EmaRsiSwingSignal(ema_length=2, rsi_length=2, safety_ema_length=4)
        bars = [
            (10.0, 10.0),
            (10.0, 10.0),
            (5.0, 5.0),
            (9.0, 10.0),
            (4.0, 4.0),
        ]
        events = [
            signal.update(
                indicator_source=close,
                condition_source=high,
                safety_source=close,
                close=close,
            )
            for close, high in bars
        ]
        self.assertEqual(events, [None, None, "EXIT_LONG", "ENTER_LONG", "EXIT_LONG"])

    def test_protective_exit_uses_moving_close_offsets(self) -> None:
        self.assertEqual(
            protective_exit(
                reference_close=100.0,
                high=108.0,
                low=94.8,
                stop_loss=0.051,
                take_profit=0.096,
            ),
            "STOP_LOSS",
        )
        self.assertEqual(
            protective_exit(
                reference_close=100.0,
                high=109.7,
                low=96.0,
                stop_loss=0.051,
                take_profit=0.096,
            ),
            "TAKE_PROFIT",
        )


class EmaRsiSwingConfigTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = EmaRsiSwingSniperConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=50,
            indicator_source="close",
            condition_source="high",
            rsi_length=25,
            safety_ema_length=70,
            safety_source="close",
            stop_loss=0.051,
            take_profit=0.096,
        )
        self.assertEqual(config.ema_length, 50)
        self.assertEqual(config.condition_source, "high")
        self.assertAlmostEqual(config.stop_loss, 0.051)
        self.assertAlmostEqual(config.take_profit, 0.096)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = EmaRsiSwingSniperConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.spec.timedelta, BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        ).spec.timedelta)
        self.assertGreaterEqual(config.warmup_days * 24, max(config.ema_length, config.rsi_length, config.safety_ema_length))


if __name__ == "__main__":
    unittest.main()
