from __future__ import annotations
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
import strategies.atr_volume_dynamic_signal as package
from strategies.atr_volume_dynamic_signal.strategy import AtrVolumeDynamicSignal
from strategies.atr_volume_dynamic_signal.strategy import AtrVolumeDynamicSignalConfig
from strategies.atr_volume_dynamic_signal.strategy import evaluate_bar_decision


class AtrVolumeDynamicSignalTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = AtrVolumeDynamicSignalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000,
            order_fraction=0.3,
        )

        strategy = AtrVolumeDynamicSignal(config)

        self.assertEqual(config.sma_length, 50)
        self.assertEqual(config.atr_length, 20)
        self.assertEqual(config.signal_line_offset, 1)
        self.assertEqual(config.volume_multiplier, 1.5)
        self.assertIsInstance(config, ManagedStrategyConfig)
        self.assertIsNotNone(strategy)

    def test_entry_crosses_preserve_direction_and_volume_threshold(self):
        buy = evaluate_bar_decision(
            low=101.0,
            high=104.0,
            close=103.0,
            volume=151.0,
            signal_line=100.0,
            average_volume=100.0,
            previous_low=99.0,
            previous_high=103.0,
            previous_signal_line=100.0,
            volume_multiplier=1.5,
        )
        sell = evaluate_bar_decision(
            low=96.0,
            high=99.0,
            close=97.0,
            volume=151.0,
            signal_line=100.0,
            average_volume=100.0,
            previous_low=97.0,
            previous_high=101.0,
            previous_signal_line=100.0,
            volume_multiplier=1.5,
        )
        equal_volume = evaluate_bar_decision(
            low=101.0,
            high=104.0,
            close=103.0,
            volume=150.0,
            signal_line=100.0,
            average_volume=100.0,
            previous_low=100.0,
            previous_high=103.0,
            previous_signal_line=100.0,
            volume_multiplier=1.5,
        )

        self.assertTrue(buy.buy)
        self.assertFalse(buy.sell)
        self.assertFalse(sell.buy)
        self.assertTrue(sell.sell)
        self.assertFalse(equal_volume.buy)

    def test_exit_signals_use_strict_prior_bar_extremes(self):
        below_low = evaluate_bar_decision(
            low=94.0,
            high=101.0,
            close=94.9,
            volume=1.0,
            signal_line=None,
            average_volume=None,
            previous_low=95.0,
            previous_high=105.0,
            previous_signal_line=None,
            volume_multiplier=1.5,
        )
        above_high = evaluate_bar_decision(
            low=99.0,
            high=106.0,
            close=105.1,
            volume=1.0,
            signal_line=None,
            average_volume=None,
            previous_low=95.0,
            previous_high=105.0,
            previous_signal_line=None,
            volume_multiplier=1.5,
        )
        equal_extremes = evaluate_bar_decision(
            low=95.0,
            high=105.0,
            close=95.0,
            volume=1.0,
            signal_line=None,
            average_volume=None,
            previous_low=95.0,
            previous_high=105.0,
            previous_signal_line=None,
            volume_multiplier=1.5,
        )

        self.assertTrue(below_low.exit_long)
        self.assertTrue(above_high.exit_short)
        self.assertFalse(equal_extremes.exit_long)
        self.assertFalse(equal_extremes.exit_short)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrVolumeDynamicSignalConfig])
        self.assertEqual(strategies, [AtrVolumeDynamicSignal])

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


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
                price=100.0,
                contract_multiplier=1.0,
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
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()
