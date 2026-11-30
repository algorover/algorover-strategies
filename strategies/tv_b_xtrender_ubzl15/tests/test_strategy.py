import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_b_xtrender_ubzl15 import BXtrenderUbzl15Config, BXtrenderUbzl15


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = BXtrenderUbzl15Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertTrue(c.ma_use)
        BXtrenderUbzl15(c)

    def test_emit_and_portfolio_patterns(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "strategy.py").read_text()
        self.assertIn("STRATEGY_SLUG", src)
        self.assertNotRegex(src, r"net_position\([^)]+\)\.signed_qty")
        self.assertNotRegex(src, r"emit_order_sizing_approved\(self")



if __name__ == "__main__":
    unittest.main()
