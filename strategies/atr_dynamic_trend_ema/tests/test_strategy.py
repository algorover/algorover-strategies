from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_dynamic_trend_ema as package
from strategies.atr_dynamic_trend_ema.strategy import AtrDynamicTrendEma
from strategies.atr_dynamic_trend_ema.strategy import AtrDynamicTrendEmaConfig
from strategies.atr_dynamic_trend_ema.strategy import crossover_signal
from strategies.atr_dynamic_trend_ema.strategy import update_trailing_stop


class AtrDynamicTrendEmaTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = AtrDynamicTrendEmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=10000, order_fraction=0.3,
        )

        strategy = AtrDynamicTrendEma(config)

        self.assertEqual(config.sensitivity, 1.0)
        self.assertEqual(config.atr_period, 10)
        self.assertFalse(config.use_hlc3)
        self.assertIsNotNone(strategy)

    def test_trailing_stop_matches_all_source_branches(self):
        self.assertEqual(
            update_trailing_stop(
                source=100.0,
                previous_source=None,
                previous_stop=None,
                loss=5.0,
            ),
            105.0,
        )
        self.assertEqual(
            update_trailing_stop(
                source=112.0,
                previous_source=110.0,
                previous_stop=100.0,
                loss=5.0,
            ),
            107.0,
        )
        self.assertEqual(
            update_trailing_stop(
                source=88.0,
                previous_source=90.0,
                previous_stop=100.0,
                loss=5.0,
            ),
            93.0,
        )
        self.assertEqual(
            update_trailing_stop(
                source=104.0,
                previous_source=95.0,
                previous_stop=100.0,
                loss=5.0,
            ),
            99.0,
        )

    def test_crossover_signal_preserves_direction_and_strict_comparison(self):
        self.assertEqual(
            crossover_signal(
                source=106.0,
                previous_source=99.0,
                stop=101.0,
                previous_stop=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            crossover_signal(
                source=94.0,
                previous_source=101.0,
                stop=99.0,
                previous_stop=100.0,
            ),
            (False, True),
        )
        self.assertEqual(
            crossover_signal(
                source=100.0,
                previous_source=99.0,
                stop=100.0,
                previous_stop=100.0,
            ),
            (False, False),
        )

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrDynamicTrendEmaConfig])
        self.assertEqual(strategies, [AtrDynamicTrendEma])



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000,
                current_gross_exposure=7001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=7001.0,
            )

if __name__ == "__main__":
    unittest.main()
