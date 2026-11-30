import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_intraday_supertrend_macd import (
    DynamicIntradaySupertrendMacd,
    DynamicIntradaySupertrendMacdConfig,
)
from strategies.dynamic_intraday_supertrend_macd.strategy import _SignalEngine


class StrategyTests(unittest.TestCase):
    def test_fmz_numeric_defaults_construct_explicitly(self):
        config = DynamicIntradaySupertrendMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"
            ),
            atr_period=7,
            factor=1.0,
            macd_fast=2,
            macd_slow=8,
            macd_signal=4,
            order_fraction=1.0,
        )
        strategy = DynamicIntradaySupertrendMacd(config)
        self.assertIsInstance(strategy, DynamicIntradaySupertrendMacd)

    def test_daily_exit_takes_priority(self):
        engine = _SignalEngine(atr_period=1, factor=1.0, macd_fast=2, macd_slow=8, macd_signal=4)
        start = datetime(2026, 8, 20, 14, 30, tzinfo=timezone.utc)
        for index in range(17):
            close_time = start + timedelta(minutes=index * 3)
            decision = engine.update(
                high=101.0 + index,
                low=99.0 + index,
                close=100.0 + index,
                close_time=close_time,
            )
        self.assertTrue(decision.close_all)
        self.assertFalse(decision.close_long)
        self.assertFalse(decision.close_short)
        self.assertFalse(decision.enter_long)
        self.assertFalse(decision.enter_short)

    def test_daily_entry_uses_prior_positive_macd_histogram(self):
        engine = _SignalEngine(atr_period=7, factor=1.0, macd_fast=2, macd_slow=8, macd_signal=4)
        start = datetime(2026, 8, 20, 8, 30, tzinfo=timezone.utc)
        for index in range(22):
            close_time = start + timedelta(minutes=index * 3)
            close = 100.0 + index
            decision = engine.update(
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                close_time=close_time,
            )
        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.enter_short)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DynamicIntradaySupertrendMacdConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_period=strategy_data["atr_period"],
            factor=strategy_data["factor"],
            macd_fast=strategy_data["macd_fast"],
            macd_slow=strategy_data["macd_slow"],
            macd_signal=strategy_data["macd_signal"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "dynamic_intraday_supertrend_macd",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DynamicIntradaySupertrendMacd)
        self.assertIs(resolved.config_cls, DynamicIntradaySupertrendMacdConfig)


if __name__ == "__main__":
    unittest.main()
