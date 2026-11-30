import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_hama_nsdt_cd70e import HamaNsdtCd70eConfig, HamaNsdtCd70e


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = HamaNsdtCd70eConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.entry_ma_len, 55)
        HamaNsdtCd70e(c)

    def test_emit_and_portfolio_patterns(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "strategy.py").read_text()
        self.assertIn("STRATEGY_SLUG", src)
        self.assertNotRegex(src, r"net_position\([^)]+\)\.signed_qty")
        self.assertNotRegex(src, r"emit_order_sizing_approved\(self")



if __name__ == "__main__":
    unittest.main()
