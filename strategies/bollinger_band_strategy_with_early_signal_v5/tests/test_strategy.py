from __future__ import annotations

import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bollinger_band_strategy_with_early_signal_v5 import (
    BollingerBandEarlySignalStrategy,
)
from strategies.bollinger_band_strategy_with_early_signal_v5 import (
    BollingerBandEarlySignalStrategyConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandEarlySignalStrategyTest(unittest.TestCase):
    def make_strategy(self, length: int = 3) -> BollingerBandEarlySignalStrategy:
        config = BollingerBandEarlySignalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.01,
            max_total_exposure_fraction=0.01, max_equivalent_leverage=1.0,
            length=length,
            multiplier=0.5,
        )
        return BollingerBandEarlySignalStrategy(config)

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = BollingerBandEarlySignalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.01,
            max_total_exposure_fraction=0.01, max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 1.5)
        self.assertEqual(config.risk_reward_ratio, 3.0)
        self.assertEqual(config.stop_buffer_fraction, 0.05)

    def test_breach_level_from_two_bars_ago_persists(self) -> None:
        strategy = self.make_strategy()
        values = [
            (10.0, 9.0, 9.0),
            (10.0, 9.0, 9.0),
            (8.5, 8.0, 8.0),
            (9.0, 8.5, 8.8),
            (10.5, 9.5, 10.0),
            (10.4, 9.6, 10.0),
        ]
        signals = [strategy._update_values(*value) for value in values]

        self.assertEqual(signals[-2], (True, False))
        self.assertEqual(signals[-1], (True, False))

    def test_source_exit_formulas_are_symmetric(self) -> None:
        long_prices = BollingerBandEarlySignalStrategy._exit_prices(
            OrderSide.BUY, 110.0, 100.0, 105.0, 0.05, 3.0
        )
        short_prices = BollingerBandEarlySignalStrategy._exit_prices(
            OrderSide.SELL, 110.0, 100.0, 105.0, 0.05, 3.0
        )

        self.assertEqual(long_prices, (99.5, 121.5))
        self.assertEqual(short_prices, (110.5, 88.5))

    def test_ema_starts_from_the_first_source_value(self) -> None:
        strategy = self.make_strategy(length=3)

        self.assertIsNone(strategy._update_bands(3.0))
        self.assertIsNone(strategy._update_bands(6.0))
        bands = strategy._update_bands(9.0)

        self.assertIsNotNone(bands)
        self.assertEqual(strategy._ema, 6.75)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bollinger_band_strategy_with_early_signal_v5 as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BollingerBandEarlySignalStrategyConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BollingerBandEarlySignalStrategy)
        ]

        self.assertEqual(concrete_configs, [BollingerBandEarlySignalStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandEarlySignalStrategy])
        self.assertEqual(
            package.__all__,
            ["BollingerBandEarlySignalStrategy", "BollingerBandEarlySignalStrategyConfig"],
        )

    def test_default_config_is_loadable_and_internally_consistent(self) -> None:
        defaults = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = defaults["strategy"]

        config = BollingerBandEarlySignalStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            length=strategy_data["length"],
            multiplier=strategy_data["multiplier"],
            risk_reward_ratio=strategy_data["risk_reward_ratio"],
            stop_buffer_fraction=strategy_data["stop_buffer_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)

    def test_managed_sizing_rejects_filled_and_reserved_exposure(self) -> None:
        strategy = self.make_strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_band_strategy_with_early_signal_v5.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(1000.0)
        self.assertEqual(quantity.as_double(), 1.0)
        for snapshot in ((100000.0, 100000.0, 0.0), (100000.0, 0.0, 100000.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_band_strategy_with_early_signal_v5.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(1000.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
