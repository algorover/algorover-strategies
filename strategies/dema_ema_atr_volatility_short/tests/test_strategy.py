from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.dema_ema_atr_volatility_short as strategy_package
from strategies.dema_ema_atr_volatility_short.strategy import DailyAtrFilter
from strategies.dema_ema_atr_volatility_short.strategy import DemaEmaAtrVolatilityShort
from strategies.dema_ema_atr_volatility_short.strategy import DemaEmaAtrVolatilityShortConfig
from strategies.dema_ema_atr_volatility_short.strategy import PineEma
from strategies.dema_ema_atr_volatility_short.strategy import WilderAtr


class DemaEmaAtrVolatilityShortTests(unittest.TestCase):
    def test_ema_uses_first_value_seed(self) -> None:
        indicator = PineEma(3)
        self.assertEqual(indicator.update(10.0), 10.0)
        self.assertEqual(indicator.update(14.0), 12.0)

    def test_wilder_atr_uses_sma_seed_and_recursive_smoothing(self) -> None:
        indicator = WilderAtr(3)
        self.assertIsNone(indicator.update(2.0, 1.0, 1.5))
        self.assertIsNone(indicator.update(4.0, 2.0, 3.0))
        self.assertEqual(indicator.update(6.0, 3.0, 5.0), 13.0 / 6.0)
        self.assertAlmostEqual(float(indicator.update(8.0, 4.0, 7.0)), 25.0 / 9.0)

    def test_daily_filter_only_exposes_confirmed_days(self) -> None:
        indicator = DailyAtrFilter(atr_length=2, ma_length=2, ma_type="EMA")
        hour = 3_600_000_000_000
        indicator.update(hour, 11.0, 9.0, 10.0)
        indicator.update(24 * hour, 12.0, 8.0, 11.0)
        self.assertIsNone(indicator.atr_value)
        indicator.update(25 * hour, 13.0, 10.0, 12.0)
        indicator.update(48 * hour, 14.0, 11.0, 13.0)
        indicator.update(49 * hour, 15.0, 12.0, 14.0)
        self.assertEqual(indicator.atr_value, 4.0)
        self.assertAlmostEqual(float(indicator.ma_value), 4.0 / 13.0 * 100.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [DemaEmaAtrVolatilityShortConfig])
        self.assertEqual(strategies, [DemaEmaAtrVolatilityShort])

    def test_discovery_and_metadata_preserve_migration_contract(self) -> None:
        resolved = resolve_strategy("dema_ema_atr_volatility_short", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DemaEmaAtrVolatilityShort)
        self.assertIs(resolved.config_cls, DemaEmaAtrVolatilityShortConfig)
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        strategy = default["strategy"]
        self.assertEqual(strategy["bar_type"], "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.assertEqual(strategy["dema_length"], 12)
        self.assertEqual(strategy["ema_length"], 25)
        self.assertEqual(strategy["atr_lookback"], 14)
        self.assertEqual(strategy["atr_ma_length"], 20)
        self.assertEqual(strategy["stop_loss_atr_or_percent"], 5.0)
        self.assertEqual(strategy["stop_multiplier"], 1.0)
        self.assertEqual(strategy["minimum_profit_percent"], 20.0)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_short_holding_exit_before_atr_ready_or_cross():
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=168),
        _daily_filter=SimpleNamespace(update=Mock(),atr_value=None,ma_value=None),
        _hourly_atr=SimpleNamespace(update=lambda *args:None),
        _dema_first=SimpleNamespace(update=lambda _:100),_dema_second=SimpleNamespace(update=lambda _:100),
        _ema=SimpleNamespace(update=lambda _:100),_previous_dema=100,_previous_ema=100,_held_bars=167,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter_short=Mock())
    strategy._holding_limit_reached=lambda:DemaEmaAtrVolatilityShort._holding_limit_reached(strategy)
    bar=SimpleNamespace(high=scalar(110),low=scalar(99),close=scalar(108),ts_event=1)
    DemaEmaAtrVolatilityShort._update(strategy,bar,True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter_short.assert_not_called()
