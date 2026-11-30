from __future__ import annotations

import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_bands_momentum_breakout_strategy as strategy_package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.bollinger_bands_momentum_breakout_strategy.strategy import (
    BollingerBandsMomentumBreakoutStrategy,
)
from strategies.bollinger_bands_momentum_breakout_strategy.strategy import (
    BollingerBandsMomentumBreakoutStrategyConfig,
)


class BollingerBandsMomentumBreakoutStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [BollingerBandsMomentumBreakoutStrategyConfig])
        self.assertEqual(strategies, [BollingerBandsMomentumBreakoutStrategy])

    def test_default_config_matches_recommended_benchmark(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        parameters = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        self.assertEqual(parameters["instrument_id"], market["instrument_id"])
        self.assertEqual(parameters["bar_type"], market["bar_type"])
        self.assertEqual(parameters["length"], 118)
        self.assertEqual(parameters["order_fraction"], 0.3)
        self.assertFalse(payload["backtest"]["download"])

    def test_cross_direction_matches_pine_crossover_semantics(self) -> None:
        signal = BollingerBandsMomentumBreakoutStrategy._cross_direction

        self.assertEqual(
            signal(
                previous_close=99.0,
                previous_basis=100.0,
                close=101.0,
                basis=100.0,
                initialized=True,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            signal(
                previous_close=101.0,
                previous_basis=100.0,
                close=99.0,
                basis=100.0,
                initialized=True,
            ),
            OrderSide.SELL,
        )
        self.assertIsNone(
            signal(
                previous_close=101.0,
                previous_basis=100.0,
                close=102.0,
                basis=100.0,
                initialized=True,
            ),
        )

    def test_config_constructs_with_compiled_indicator_types(self) -> None:
        config = BollingerBandsMomentumBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.9, max_equivalent_leverage=1.0,
        )
        strategy = BollingerBandsMomentumBreakoutStrategy(config)

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 1.5)
        self.assertIsNotNone(strategy.bollinger)

    def test_reversal_quantity_uses_shared_current_and_reserved_exposure_gate(self) -> None:
        strategy = BollingerBandsMomentumBreakoutStrategy(
            BollingerBandsMomentumBreakoutStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.9, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_momentum_breakout_strategy.strategy.sizing_snapshot", return_value=(100.0, 30.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0, 2.0)
        self.assertEqual(quantity.as_double(), 6.0)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("bollinger_bands_momentum_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertEqual(
            resolved.strategy_path,
            "strategies.bollinger_bands_momentum_breakout_strategy.strategy:"
            "BollingerBandsMomentumBreakoutStrategy",
        )
        self.assertEqual(
            resolved.config_path,
            "strategies.bollinger_bands_momentum_breakout_strategy.strategy:"
            "BollingerBandsMomentumBreakoutStrategyConfig",
        )


if __name__ == "__main__":
    unittest.main()
