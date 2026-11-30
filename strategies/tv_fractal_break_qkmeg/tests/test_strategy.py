import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_fractal_break_qkmeg import FractalBreakQkmegConfig, FractalBreakQkmeg


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = FractalBreakQkmegConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            
            **{k: v for k, v in {"warmup_days": 30}.items() if k not in ("daily_bar_type",)},
        )
        self.assertEqual(c.order_fraction, 0.3)
        FractalBreakQkmeg(c)



if __name__ == "__main__":
    unittest.main()
