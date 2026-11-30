import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_atr_stop_3vxqe import AtrStop3vxqeConfig, AtrStop3vxqe


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = AtrStop3vxqeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            
            **{k: v for k, v in {"fast_sma": 15, "slow_sma": 45, "atr_mult": 2.0, "warmup_days": 60}.items() if k not in ("daily_bar_type",)},
        )
        self.assertEqual(c.fast_sma, 15)
        AtrStop3vxqe(c)



if __name__ == "__main__":
    unittest.main()
