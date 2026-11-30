import json
import importlib.util
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.objects import Quantity

class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        path = Path(__file__).parents[1] / 'strategy.py'
        spec = importlib.util.spec_from_file_location('migrated_strategy', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        getattr(module, 'BtcEthSolMultiCycleBasketQuantelseConfig')(**values)

    def test_managed_sizing_counts_current_and_reserved_exposure(self):
        path = Path(__file__).parents[1] / 'strategy.py'
        spec = importlib.util.spec_from_file_location('migrated_strategy_sizing', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = module.BtcEthSolMultiCycleBasketQuantelseConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = module.BtcEthSolMultiCycleBasketQuantelse(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch.object(module, "sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 1.5)

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch.object(module, "sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")

    def test_average_entry_uses_open_position_average_fill(self):
        path = Path(__file__).parents[1] / 'strategy.py'
        spec = importlib.util.spec_from_file_location('migrated_strategy_entry', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        config = module.BtcEthSolMultiCycleBasketQuantelseConfig(**values)
        fake = SimpleNamespace(config=config, id="test", cache=SimpleNamespace(
            positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=123.45)]))
        self.assertEqual(module.BtcEthSolMultiCycleBasketQuantelse._average_entry(fake), 123.45)
        fake.cache = SimpleNamespace(positions_open=lambda **kwargs: [])
        self.assertIsNone(module.BtcEthSolMultiCycleBasketQuantelse._average_entry(fake))

if __name__ == '__main__':
    unittest.main()
