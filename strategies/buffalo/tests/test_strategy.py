import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.buffalo import Buffalo, BuffaloConfig


class BuffaloTests(unittest.TestCase):
    def test_default_config_uses_managed_sizing(self):
        values = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())["strategy"]
        config = BuffaloConfig(**values)
        self.assertEqual(config.order_fraction, 0.95)
        self.assertEqual(config.max_total_exposure_fraction, 0.95)

    def test_sizing_uses_current_equity_and_reserved_exposure(self):
        strategy = Buffalo(BuffaloConfig(
            instrument_id=InstrumentId.from_str("ETH-USDT-SWAP.OKX"),
            bar_type=BarType.from_str("ETH-USDT-SWAP.OKX-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.95,
            max_total_exposure_fraction=0.95, max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.buffalo.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._qty(2000.0)
        self.assertAlmostEqual(quantity.as_double(), 47.5)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())
        with patch("strategies.buffalo.strategy.sizing_snapshot", return_value=(100000.0, 95000.0, 0.0)):
            self.assertIsNone(strategy._qty(2000.0))

    def test_existing_trail_and_time_exit_are_reduce_only(self):
        source = (Path(__file__).parents[1] / "strategy.py").read_text()
        self.assertIn("if stopped or self._age >= self.config.max_hold_bars:", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)

    def test_manifest_defines_every_default_strategy_parameter(self):
        root = Path(__file__).parents[1]
        values = json.loads((root / "configs/default.json").read_text())["strategy"]
        manifest = json.loads((root / "marketplace.json").read_text())
        definitions = {item["name"] for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions, set(values))


if __name__ == "__main__":
    unittest.main()
