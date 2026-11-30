import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.noro_shifted_moving_average_stop_loss_strategy import (
    NoroShiftedMovingAverageStopLossStrategy,
)
from strategies.noro_shifted_moving_average_stop_loss_strategy import (
    NoroShiftedMovingAverageStopLossStrategyConfig,
)
from strategies.noro_shifted_moving_average_stop_loss_strategy.strategy import (
    long_exit_prices,
    shifted_entry_price,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = NoroShiftedMovingAverageStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            sma_period=3,
            long_line_pct=-5.0,
            take_profit_pct=5.0,
            stop_loss_pct=2.0,
        )
        strategy = NoroShiftedMovingAverageStopLossStrategy(config)
        self.assertEqual(strategy.config.sma_period, 3)
        self.assertEqual(strategy.config.long_line_pct, -5.0)

    def test_source_price_formulas(self):
        self.assertAlmostEqual(shifted_entry_price(100.0, -5.0), 95.0)
        self.assertEqual(long_exit_prices(100.0, 5.0, 2.0), (105.0, 98.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = NoroShiftedMovingAverageStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            sma_period=strategy_data["sma_period"],
            long_line_pct=strategy_data["long_line_pct"],
            take_profit_pct=strategy_data["take_profit_pct"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            notional_fraction=strategy_data["notional_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )

    def test_discovery_resolves_package(self):
        resolved = resolve_strategy("noro_shifted_moving_average_stop_loss_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(
            resolved.strategy_cls,
            NoroShiftedMovingAverageStopLossStrategy,
        )
        self.assertIs(
            resolved.config_cls,
            NoroShiftedMovingAverageStopLossStrategyConfig,
        )


if __name__ == "__main__":
    unittest.main()
