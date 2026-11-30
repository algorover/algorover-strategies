from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.badger import Badger, BadgerConfig
from strategies.badger.strategy import _trailing_lock_pct

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


class TrailingLockPctTest(unittest.TestCase):
    def test_ladder_thresholds_match_source(self) -> None:
        self.assertIsNone(_trailing_lock_pct(9.9))
        self.assertEqual(_trailing_lock_pct(10.0), 0.0)
        self.assertEqual(_trailing_lock_pct(20.0), 25.0)
        self.assertEqual(_trailing_lock_pct(100.0), 85.0)


class PackageContractTest(unittest.TestCase):
    def test_config_constructs_from_default_preset(self) -> None:
        config = BadgerConfig(
            instrument_id=InstrumentId.from_str(DEFAULTS["instrument_id"]),
            bar_type=BarType.from_str(DEFAULTS["bar_type"]),
            initial_capital=float(DEFAULTS["initial_capital"]),
            order_fraction=float(DEFAULTS["order_fraction"]),
            leverage=float(DEFAULTS["leverage"]),
            max_equivalent_leverage=float(DEFAULTS["max_equivalent_leverage"]),
        )
        strategy = Badger(config)
        self.assertEqual(strategy.config.breakout_lookback_hours, 30)
        self.assertEqual(strategy.config.stop_loss_roe_pct, 20.0)

    def test_exports_one_concrete_config_and_strategy(self) -> None:
        import strategies.badger as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [BadgerConfig])
        self.assertEqual(strategies, [Badger])

    def test_local_discovery_resolves_the_package(self) -> None:
        resolved = resolve_strategy(
            "badger",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, Badger)
        self.assertIs(resolved.config_cls, BadgerConfig)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=3000.0,
                current_equity=equity,
                current_gross_exposure=exposure_cap - order_notional + 1.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=3000.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()
