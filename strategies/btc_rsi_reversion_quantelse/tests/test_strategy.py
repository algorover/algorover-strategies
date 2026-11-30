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

from strategies.btc_rsi_reversion_quantelse import BtcRsiReversionQuantelse, BtcRsiReversionQuantelseConfig

class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        values = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        config = BtcRsiReversionQuantelseConfig(**values)
        self.assertEqual(config.max_total_exposure_fraction, 0.6)

    def test_managed_sizing_uses_current_equity(self):
        strategy = BtcRsiReversionQuantelse(BtcRsiReversionQuantelseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.6, max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.btc_rsi_reversion_quantelse.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._qty(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 0.6)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())

    def test_stop_and_signal_exits_are_reduce_only(self):
        source = (Path(__file__).parents[1] / "strategy.py").read_text()
        self.assertIn("def _loss_stop_hit(self, close: float)", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)

if __name__ == '__main__':
    unittest.main()
