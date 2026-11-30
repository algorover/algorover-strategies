from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_trading_strategy import VwapTradingStrategy
from strategies.vwap_trading_strategy import VwapTradingStrategyConfig
from strategies.vwap_trading_strategy.strategy import _in_session
from strategies.vwap_trading_strategy.strategy import _SignalInputs
from strategies.vwap_trading_strategy.strategy import _signal_action


class VwapTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = VwapTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=21,
            stop_loss_points=100.0,
            target_points=200.0,
            entry_session="0950-1430",
            exit_session="1515-1525",
            warmup_days=2,
        )
        strategy = VwapTradingStrategy(config)
        self.assertEqual(strategy.config.ema_length, 21)
        self.assertEqual(strategy.config.stop_loss_points, 100.0)
        self.assertEqual(strategy.config.target_points, 200.0)

    def test_long_entry_and_fixed_point_exit(self) -> None:
        entry = _SignalInputs(
            open=109.0,
            close=112.0,
            volume=20.0,
            previous_volume=10.0,
            ema=110.0,
            vwap=111.0,
            previous_close=108.0,
            previous_ema=109.0,
            previous_vwap=109.5,
            entry_allowed=True,
            exit_time=False,
            position_side=0,
            entry_price=None,
            stop_loss_points=100.0,
            target_points=200.0,
        )
        self.assertEqual(_signal_action(entry), "enter_long")
        target_exit = _SignalInputs(
            **{**entry.__dict__, "close": 312.0, "position_side": 1, "entry_price": 112.0},
        )
        self.assertEqual(_signal_action(target_exit), "exit_long")

    def test_short_entry_and_indicator_cross_exit(self) -> None:
        short_entry = _SignalInputs(
            open=101.0,
            close=98.0,
            volume=20.0,
            previous_volume=10.0,
            ema=99.0,
            vwap=100.0,
            previous_close=102.0,
            previous_ema=101.0,
            previous_vwap=101.0,
            entry_allowed=True,
            exit_time=False,
            position_side=0,
            entry_price=None,
            stop_loss_points=100.0,
            target_points=200.0,
        )
        self.assertEqual(_signal_action(short_entry), "enter_short")
        cross_exit = _SignalInputs(
            **{
                **short_entry.__dict__,
                "open": 100.0,
                "close": 102.0,
                "ema": 101.0,
                "vwap": 101.0,
                "previous_close": 100.0,
                "position_side": -1,
                "entry_price": 98.0,
                "entry_allowed": False,
            },
        )
        self.assertEqual(_signal_action(cross_exit), "exit_short")

    def test_sessions_use_bar_open_and_exclude_end(self) -> None:
        self.assertTrue(_in_session(datetime(2026, 8, 17, 10, tzinfo=timezone.utc), "0950-1430"))
        self.assertFalse(_in_session(datetime(2026, 8, 17, 15, tzinfo=timezone.utc), "1515-1525"))
        self.assertTrue(_in_session(datetime(2026, 8, 17, 15, 20, tzinfo=timezone.utc), "1515-1525"))
        self.assertFalse(_in_session(datetime(2026, 8, 17, 15, 25, tzinfo=timezone.utc), "1515-1525"))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = VwapTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ema_length=strategy_data["ema_length"],
            stop_loss_points=strategy_data["stop_loss_points"],
            target_points=strategy_data["target_points"],
            entry_session=strategy_data["entry_session"],
            exit_session=strategy_data["exit_session"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "vwap_trading_strategy", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIsNotNone(descriptor)


if __name__ == "__main__":
    unittest.main()
