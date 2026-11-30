import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

import strategies.blackcat_l1_martingale_scalping_strategy as strategy_package
from strategies.blackcat_l1_martingale_scalping_strategy import (
    BlackcatL1MartingaleScalpingStrategy,
)
from strategies.blackcat_l1_martingale_scalping_strategy import (
    BlackcatL1MartingaleScalpingStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            "initial_capital": 100000.0,
            "leverage": 1.0,
            "order_fraction": 0.0005868,
            "max_total_exposure_fraction": 0.002934,
            "max_equivalent_leverage": 0.002934,
        }
        values.update(overrides)
        return BlackcatL1MartingaleScalpingStrategy(
            BlackcatL1MartingaleScalpingStrategyConfig(**values),
        )

    def test_explicit_fmz_defaults_construct(self):
        strategy = self.make_strategy(
            take_profit=1.03,
            stop_loss=0.95,
            trading_mode="Long",
        )
        self.assertEqual(strategy.config.take_profit, 1.03)
        self.assertEqual(strategy.config.stop_loss, 0.95)
        self.assertEqual(strategy.config.trading_mode, "Long")
        self.assertEqual(strategy.config.order_fraction, 0.0005868)

    def test_package_exports_only_strategy_pair(self):
        self.assertEqual(
            strategy_package.__all__,
            [
                "BlackcatL1MartingaleScalpingStrategy",
                "BlackcatL1MartingaleScalpingStrategyConfig",
            ],
        )

    def test_sma_state_is_available_after_eight_bars(self):
        strategy = self.make_strategy()
        states = [strategy._advance(value) for value in [1, 1, 1, 1, 1, 1, 1, 2]]
        self.assertTrue(all(state is None for state in states[:7]))
        self.assertEqual(states[-1], (True, False))

    def test_sma_state_preserves_short_direction(self):
        strategy = self.make_strategy(trading_mode="BiDir")
        state = None
        for value in [2, 2, 2, 2, 2, 2, 2, 1]:
            state = strategy._advance(value)
        self.assertEqual(state, (False, True))

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = BlackcatL1MartingaleScalpingStrategyConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))

    def test_marketplace_version_matches_assignment(self):
        manifest_path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "blackcat-l1-martingale-scalping-strategy")

    def test_invalid_trading_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trading_mode"):
            self.make_strategy(trading_mode="Invalid")

    def test_managed_leg_quantity_maps_one_hype_and_caps_five_legs(self):
        strategy = self.make_strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.6f}"),
        )
        output = StringIO()
        with patch(
            "strategies.blackcat_l1_martingale_scalping_strategy.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._quantity(58.68)
        self.assertEqual(quantity.as_double(), 1.0)
        for gross, reserved in ((293.4, 0.0), (0.0, 293.4)):
            output = StringIO()
            with patch(
                "strategies.blackcat_l1_martingale_scalping_strategy.strategy.sizing_snapshot",
                return_value=(100000.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._quantity(58.68))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())


if __name__ == "__main__":
    unittest.main()
