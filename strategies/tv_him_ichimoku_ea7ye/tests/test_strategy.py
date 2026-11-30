import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_him_ichimoku_ea7ye import HimIchimokuEa7yeConfig, HimIchimokuEa7ye


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = HimIchimokuEa7yeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.tenkan, 9)
        HimIchimokuEa7ye(c)

    def test_emit_and_portfolio_patterns(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "strategy.py").read_text()
        self.assertIn("STRATEGY_SLUG", src)
        self.assertNotRegex(src, r"net_position\([^)]+\)\.signed_qty")
        self.assertNotRegex(src, r"emit_order_sizing_approved\(self")



if __name__ == "__main__":
    unittest.main()
