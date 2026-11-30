import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_strong_trend_tracking_stop_loss import (
    DualStrongTrendTrackingStopLoss,
    DualStrongTrendTrackingStopLossConfig,
)
from strategies.dual_strong_trend_tracking_stop_loss.strategy import (
    _SupertrendLine,
    _cross_signals,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualStrongTrendTrackingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            atr_period=1,
            atr_multiplier=3.0,
            initial_stop_loss_percent=3.0,
            rsi_period=7,
            trend_ema_period=200,
            trade_size=12.0,
        )
        self.assertEqual(config.atr_period, 1)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertEqual(config.trade_size, 12.0)
        self.assertIsInstance(DualStrongTrendTrackingStopLoss(config), DualStrongTrendTrackingStopLoss)

    def test_supertrend_uses_previous_stops_for_direction_flip(self) -> None:
        line = _SupertrendLine(atr_period=1, atr_multiplier=1.0)
        self.assertEqual(line.update(11.0, 9.0, 10.0), 8.0)
        self.assertEqual(line.update(12.0, 10.0, 11.0), 9.0)
        self.assertEqual(line.update(9.0, 7.0, 7.5), 12.0)
        self.assertEqual(line.direction, -1)

    def test_cross_signals_match_pine_strict_current_comparison(self) -> None:
        self.assertEqual(_cross_signals(9.0, 10.0, 11.0, 10.0), (True, False))
        self.assertEqual(_cross_signals(11.0, 10.0, 9.0, 10.0), (False, True))
        self.assertEqual(_cross_signals(10.0, 10.0, 10.0, 10.0), (False, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualStrongTrendTrackingStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_strong_trend_tracking_stop_loss",
         strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualStrongTrendTrackingStopLoss)
        self.assertIs(descriptor.config_cls, DualStrongTrendTrackingStopLossConfig)


if __name__ == "__main__":
    unittest.main()
