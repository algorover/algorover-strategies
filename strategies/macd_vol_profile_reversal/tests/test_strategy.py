import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_vol_profile_reversal import (
    MacdVolProfileReversal,
    MacdVolProfileReversalConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MacdVolProfileReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdVolProfileReversal(config)
        self.assertEqual(strategy.config.fast_ma_period, 3)


if __name__ == "__main__":
    unittest.main()
