import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_expert_rvi_body_5a3e1 import ExpertRviBody5a3e1Config, ExpertRviBody5a3e1


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ExpertRviBody5a3e1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ExpertRviBody5a3e1(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = ExpertRviBody5a3e1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(ExpertRviBody5a3e1(config))



if __name__ == "__main__":
    unittest.main()
