import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_crossover_adaptive_stop_loss_take_profit import (
    DualMovingAverageAdaptiveStopEntry,
    DualMovingAverageAdaptiveStopEntryConfig,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageAdaptiveStopEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=14,
            slow_period=28,
            stop_loss_percent=2.0,
            take_profit_percent=4.0,
            trade_notional=200.0,
            warmup_days=2,
        )
        strategy = DualMovingAverageAdaptiveStopEntry(config)
        self.assertEqual(int(strategy.config.fast_period), 14)
        self.assertEqual(int(strategy.config.slow_period), 28)
        self.assertEqual(float(strategy.config.stop_loss_percent), 2.0)
        self.assertEqual(float(strategy.config.take_profit_percent), 4.0)

    def test_cross_signals_match_pine_semantics(self):
        signal = DualMovingAverageAdaptiveStopEntry.cross_signals
        self.assertEqual(signal(10.0, 10.0, 10.1, 10.0), (True, False))
        self.assertEqual(signal(10.0, 10.0, 9.9, 10.0), (False, True))
        self.assertEqual(signal(10.1, 10.0, 10.2, 10.0), (False, False))

    def test_fmz_entry_prices_are_stop_limit_parameters(self):
        prices = DualMovingAverageAdaptiveStopEntry.entry_prices(100.0, 2.0, 4.0)
        self.assertEqual(prices, (98.0, 104.0))

    def test_recommended_preset_is_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_config["instrument_id"])
        bar_type = BarType.from_str(strategy_config["bar_type"])
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertLess(strategy_config["fast_period"], strategy_config["slow_period"])
        DualMovingAverageAdaptiveStopEntryConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_period=strategy_config["fast_period"],
            slow_period=strategy_config["slow_period"],
            stop_loss_percent=strategy_config["stop_loss_percent"],
            take_profit_percent=strategy_config["take_profit_percent"],
            trade_notional=strategy_config["trade_notional"],
            warmup_days=strategy_config["warmup_days"],
        )

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_adaptive_stop_loss_take_profit"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, DualMovingAverageAdaptiveStopEntryConfig)
        self.assertIs(descriptor.strategy_cls, DualMovingAverageAdaptiveStopEntry)


if __name__ == "__main__":
    unittest.main()
