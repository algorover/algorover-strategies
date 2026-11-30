from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bb_rsi_adx_entry_points import __all__
from strategies.bb_rsi_adx_entry_points.strategy import BbRsiAdxEntryPointsConfig
from strategies.bb_rsi_adx_entry_points.strategy import BbRsiAdxEntryPointsStrategy
from strategies.bb_rsi_adx_entry_points.strategy import SourceAdx
from strategies.bb_rsi_adx_entry_points.strategy import SourceBollingerBands
from strategies.bb_rsi_adx_entry_points.strategy import entry_direction


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_deviation_and_inner_percent_band(self) -> None:
        indicator = SourceBollingerBands(length=3, standard_deviations=2.0)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.0 * deviation)
        self.assertAlmostEqual(indicator.percent_b or 0.0, (1.0 + deviation) / (2.0 * deviation))

    def test_adx_preserves_independent_wilder_warmups(self) -> None:
        indicator = SourceAdx(di_length=3, smoothing=2)
        for index in range(4):
            price = 100.0 + index
            indicator.update(price + 1.0, price - 1.0, price)
        self.assertFalse(indicator.initialized)
        indicator.update(105.0, 103.0, 104.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0)


class SourceSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.values = {
            "low": 95.0,
            "high": 105.0,
            "lower": 96.0,
            "upper": 104.0,
            "percent_b": 0.5,
            "rsi": 40.0,
            "adx": 30.0,
            "long_percent_b_min": 0.0,
            "long_rsi_min": 30.0,
            "long_rsi_max": 50.0,
            "short_percent_b_max": 1.0,
            "short_rsi_min": 50.0,
            "short_rsi_max": 70.0,
            "adx_min": 25.0,
        }

    def test_long_signal_has_source_precedence(self) -> None:
        self.assertEqual(entry_direction(**self.values), 1)

    def test_short_signal_preserves_source_direction(self) -> None:
        values = self.values | {"low": 97.0, "rsi": 60.0}
        self.assertEqual(entry_direction(**values), -1)

    def test_thresholds_are_strict(self) -> None:
        for key, boundary in (
            ("low", 96.0),
            ("percent_b", 0.0),
            ("rsi", 30.0),
            ("adx", 25.0),
        ):
            self.assertEqual(entry_direction(**(self.values | {key: boundary})), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(__all__, ["BbRsiAdxEntryPointsConfig", "BbRsiAdxEntryPointsStrategy"])
        self.assertTrue(issubclass(BbRsiAdxEntryPointsConfig, StrategyConfig))
        self.assertTrue(issubclass(BbRsiAdxEntryPointsStrategy, Strategy))

    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbRsiAdxEntryPointsStrategy:
        config = BbRsiAdxEntryPointsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=max_equivalent_leverage,
        )
        strategy = BbRsiAdxEntryPointsStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_rejection(self, output: StringIO, expected_code: str) -> None:
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], expected_code)
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_existing_position_or_reserved_order_blocks_opening(self) -> None:
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bb_rsi_adx_entry_points.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_leverage_uses_contract_multiplier_and_emits_approval(self) -> None:
        strategy = self._managed_strategy(leverage=2.0, max_equivalent_leverage=2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_entry_points.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 60.0)
        self.assertEqual(payload["context"]["actual_notional"], 60.0)

    def test_rounding_and_minimum_errors_keep_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("2.000")
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_entry_points.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_size_below_minimum")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_entry_points.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")


if __name__ == "__main__":
    unittest.main()
