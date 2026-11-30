from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tsi_crossover_strategy.strategy import _PineEma
from strategies.tsi_crossover_strategy.strategy import _entry_intent
from strategies.tsi_crossover_strategy.strategy import _session_allows
from strategies.tsi_crossover_strategy.strategy import TsiCrossoverStrategy
from strategies.tsi_crossover_strategy.strategy import TsiCrossoverStrategyConfig


class TsiCrossoverStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = TsiCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            tsi_long_length=8,
            tsi_short_length=8,
            signal_length=3,
            lower_line=-50.0,
            upper_line=50.0,
            required_bars_between_entries=12,
            warmup_days=1,
        )
        strategy = TsiCrossoverStrategy(config)
        self.assertEqual(strategy.config.tsi_long_length, 8)
        self.assertEqual(strategy.config.required_bars_between_entries, 12)

    def test_entry_intent_preserves_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(_entry_intent(-51.0, True, False, -50.0, 50.0), OrderSide.BUY)
        self.assertEqual(_entry_intent(51.0, False, True, -50.0, 50.0), OrderSide.SELL)
        self.assertIsNone(_entry_intent(-50.0, True, False, -50.0, 50.0))
        self.assertIsNone(_entry_intent(50.0, False, True, -50.0, 50.0))

    def test_pine_ema_uses_sma_seed(self) -> None:
        ema = _PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_new_york_session_is_weekday_and_end_exclusive(self) -> None:
        def ns(iso_value: str) -> int:
            dt = datetime.fromisoformat(iso_value).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1_000_000_000)

        self.assertTrue(_session_allows(ns("2026-08-17T14:00:00")))
        self.assertTrue(_session_allows(ns("2026-08-17T19:29:00")))
        self.assertFalse(_session_allows(ns("2026-08-17T19:30:00")))
        self.assertFalse(_session_allows(ns("2026-08-16T14:00:00")))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = TsiCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.lower_line, config.upper_line)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


if __name__ == "__main__":
    unittest.main()
