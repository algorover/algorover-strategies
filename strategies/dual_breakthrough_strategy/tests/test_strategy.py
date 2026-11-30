from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_breakthrough_strategy import DualBreakthroughStrategy
from strategies.dual_breakthrough_strategy import DualBreakthroughStrategyConfig
from strategies.dual_breakthrough_strategy.strategy import breakthrough_signal
from strategies.dual_breakthrough_strategy.strategy import exit_prices


class DualBreakthroughStrategyTest(unittest.TestCase):
    def test_fmz_defaults_construct_config(self) -> None:
        config = DualBreakthroughStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stop_loss_mode="none",
            stop_loss_percent=3.0,
            stop_loss_price=30.0,
            take_profit_mode="none",
            take_profit_percent=3.0,
            take_profit_price=30.0,
            warmup_days=1,
        )
        self.assertEqual(float(config.order_fraction), 0.000075065)
        self.assertEqual(config.stop_loss_mode, "none")
        self.assertEqual(config.take_profit_mode, "none")

    def test_bull_and_bear_patterns_preserve_direction(self) -> None:
        bull = breakthrough_signal(100.0, 112.0, 94.0, 108.0, 101.0, 110.0, 95.0, 109.0)
        bear = breakthrough_signal(110.0, 98.0, 105.0, 116.0, 108.0, 100.0, 104.0, 115.0)
        self.assertEqual(bull, 1)
        self.assertEqual(bear, -1)

    def test_pattern_rejects_incomplete_breakthrough(self) -> None:
        signal = breakthrough_signal(100.0, 112.0, 96.0, 108.0, 101.0, 110.0, 95.0, 109.0)
        self.assertEqual(signal, 0)

    def test_exit_prices_support_fmz_modes(self) -> None:
        self.assertEqual(
            exit_prices(100.0, 1, "percent", 3.0, 30.0, "price", 3.0, 30.0),
            (97.0, 130.0),
        )
        self.assertEqual(
            exit_prices(100.0, -1, "price", 3.0, 30.0, "percent", 3.0, 30.0),
            (130.0, 97.0),
        )
        self.assertEqual(
            exit_prices(100.0, 1, "none", 3.0, 30.0, "none", 3.0, 30.0),
            (None, None),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualBreakthroughStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            stop_loss_mode=strategy["stop_loss_mode"],
            stop_loss_percent=strategy["stop_loss_percent"],
            stop_loss_price=strategy["stop_loss_price"],
            take_profit_mode=strategy["take_profit_mode"],
            take_profit_percent=strategy["take_profit_percent"],
            take_profit_price=strategy["take_profit_price"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_breakthrough_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualBreakthroughStrategy)
        self.assertIs(descriptor.config_cls, DualBreakthroughStrategyConfig)


if __name__ == "__main__":
    unittest.main()
