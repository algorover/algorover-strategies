from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.bollinger_rsi_momentum_reversal import __all__
from strategies.bollinger_rsi_momentum_reversal.strategy import BollingerRsiMomentumReversalConfig
from strategies.bollinger_rsi_momentum_reversal.strategy import BollingerRsiMomentumReversalStrategy
from strategies.bollinger_rsi_momentum_reversal.strategy import SourceBollingerBands
from strategies.bollinger_rsi_momentum_reversal.strategy import source_signals


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_standard_deviation_and_sma_basis(self) -> None:
        indicator = SourceBollingerBands(length=3, standard_deviations=2.0)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertEqual(indicator.basis, 2.0)
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.0 * deviation)

    def test_bollinger_retains_previous_dynamic_values(self) -> None:
        indicator = SourceBollingerBands(length=2, standard_deviations=2.0)
        indicator.update(10.0)
        indicator.update(12.0)
        basis = indicator.basis
        lower = indicator.lower
        upper = indicator.upper
        indicator.update(11.0)
        self.assertEqual(indicator.previous_basis, basis)
        self.assertEqual(indicator.previous_lower, lower)
        self.assertEqual(indicator.previous_upper, upper)


class SourceSignalTest(unittest.TestCase):
    def test_buy_preserves_lower_band_crossover_and_strict_oversold_rsi(self) -> None:
        signals = source_signals(
            previous_close=90.0,
            close=96.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            previous_basis=100.0,
            basis=100.0,
            rsi=29.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (True, False, False))

    def test_sell_preserves_upper_band_crossunder_and_strict_overbought_rsi(self) -> None:
        signals = source_signals(
            previous_close=110.0,
            close=104.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            previous_basis=100.0,
            basis=100.0,
            rsi=71.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (False, True, False))

    def test_exit_triggers_on_either_middle_band_cross_direction(self) -> None:
        common = {
            "previous_lower": 80.0,
            "lower": 80.0,
            "previous_upper": 120.0,
            "upper": 120.0,
            "rsi": 50.0,
            "rsi_overbought": 70.0,
            "rsi_oversold": 30.0,
        }
        crossed_up = source_signals(
            **common,
            previous_close=100.0,
            close=101.0,
            previous_basis=100.0,
            basis=100.5,
        )
        crossed_down = source_signals(
            **common,
            previous_close=100.0,
            close=99.0,
            previous_basis=100.0,
            basis=99.5,
        )
        self.assertEqual(crossed_up, (False, False, True))
        self.assertEqual(crossed_down, (False, False, True))

    def test_rsi_thresholds_are_strict(self) -> None:
        signals = source_signals(
            previous_close=90.0,
            close=96.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            previous_basis=100.0,
            basis=100.0,
            rsi=30.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (False, False, False))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["BollingerRsiMomentumReversalConfig", "BollingerRsiMomentumReversalStrategy"],
        )
        self.assertTrue(issubclass(BollingerRsiMomentumReversalConfig, StrategyConfig))
        self.assertTrue(issubclass(BollingerRsiMomentumReversalStrategy, Strategy))

    def test_config_preserves_source_defaults_and_hourly_bars(self) -> None:
        config = BollingerRsiMomentumReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.003,
            max_total_exposure_fraction=0.006,
            max_equivalent_leverage=10.0,
        )
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.standard_deviations, 2.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.warmup_days, 2)


class ManagedSizingTest(unittest.TestCase):
    def setUp(self) -> None:
        config = BollingerRsiMomentumReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=10.0,
            order_fraction=0.003,
            max_total_exposure_fraction=0.006,
            max_equivalent_leverage=10.0,
        )
        self.strategy = BollingerRsiMomentumReversalStrategy(config)
        self.strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )

    def test_opening_sizing_emits_approval_and_counts_position_and_reservation(self) -> None:
        output = StringIO()
        with (
            patch(
                "strategies.bollinger_rsi_momentum_reversal.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = self.strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 0.15)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 3.0)

        for snapshot in ((100.0, 1000.0, 0.0), (100.0, 0.0, 1000.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bollinger_rsi_momentum_reversal.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self.strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")
            self.assertFalse(rejection["error"]["retry_safe"])
            self.assertEqual(rejection["error"]["recovery"], "correct_input")

    def test_reversal_counts_existing_gross_before_close_quantity_is_added(self) -> None:
        with (
            patch(
                "strategies.bollinger_rsi_momentum_reversal.strategy.sizing_snapshot",
                return_value=(100.0, 3.0, 0.0),
            ),
            redirect_stdout(StringIO()),
        ):
            quantity = self.strategy._qty(10.0, close_quantity=1.0)
        self.assertAlmostEqual(quantity.as_double(), 1.15)

    def test_loss_stop_uses_average_filled_entry(self) -> None:
        with (
            patch.object(self.strategy, "_average_entry_price", return_value=100.0),
            patch.object(self.strategy, "_current_side", return_value=1),
            patch.object(self.strategy, "close_all_positions"),
        ):
            self.assertTrue(self.strategy._real_loss_exit(91.0))
            self.assertFalse(self.strategy._real_loss_exit(93.0))


if __name__ == "__main__":
    unittest.main()
