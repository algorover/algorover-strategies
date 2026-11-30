from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bison import Bison, BisonConfig
from strategies.bison.scoring import margin_tier_pct


class BisonManagedSizingTests(unittest.TestCase):
    def _strategy(self) -> Bison:
        strategy = Bison(BisonConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.25,
            max_total_exposure_fraction=0.375,
            max_equivalent_leverage=3.75,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.6f}"),
        )
        return strategy

    def test_source_conviction_tiers_map_to_finite_managed_exposure(self) -> None:
        self.assertEqual(margin_tier_pct(9.0, 25.0), 25.0)
        self.assertEqual(margin_tier_pct(10.0, 25.0), 31.25)
        self.assertEqual(margin_tier_pct(12.0, 25.0), 37.5)

        strategy = self._strategy()
        output = StringIO()
        with patch(
            "strategies.bison.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._position_quantity(100.0, 1.5, 10.0)
        self.assertEqual(quantity.as_double(), 3750.0)
        approved = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(approved["event"], "order_sizing.approved")
        self.assertEqual(approved["context"]["target_notional"], 375000.0)

    def test_current_filled_and_reserved_exposure_reject_new_opening(self) -> None:
        strategy = self._strategy()
        for gross, reserved in ((375000.0, 0.0), (0.0, 375000.0)):
            output = StringIO()
            with patch(
                "strategies.bison.strategy.sizing_snapshot",
                return_value=(100000.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._position_quantity(100.0, 1.5, 10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")

    def test_close_path_is_reduce_only_and_clears_position_state(self) -> None:
        strategy = self._strategy()
        strategy._entry_price = 100.0
        strategy._entry_side = OrderSide.BUY
        strategy._entry_leverage = 10.0
        strategy._entry_ns = 1
        with patch.object(strategy, "close_all_positions") as close:
            strategy._close_position("test")
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        self.assertIsNone(strategy._entry_price)
        self.assertIsNone(strategy._entry_side)
        self.assertIsNone(strategy._entry_ns)

    def test_default_preset_managed_envelope_matches_max_tier(self) -> None:
        preset = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())
        strategy = preset["strategy"]
        config = BisonConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
        )
        maximum_fraction = margin_tier_pct(12.0, float(config.order_fraction) * 100.0) / 100.0
        self.assertAlmostEqual(maximum_fraction, config.max_total_exposure_fraction)


if __name__ == "__main__":
    unittest.main()
