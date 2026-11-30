import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_nr7id_o9mjb import Nr7idO9mjbConfig, Nr7idO9mjb


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = Nr7idO9mjbConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            
            **{k: v for k, v in {"ma_length": 14, "warmup_days": 30}.items() if k not in ("daily_bar_type",)},
        )
        self.assertEqual(c.ma_length, 14)
        Nr7idO9mjb(c)



if __name__ == "__main__":
    unittest.main()
