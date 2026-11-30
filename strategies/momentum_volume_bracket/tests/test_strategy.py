import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_volume_bracket import MomentumVolumeBracket, MomentumVolumeBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MomentumVolumeBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MomentumVolumeBracket(config)
        self.assertEqual(strategy.config.volume_threshold, 2.0)


if __name__ == "__main__":
    unittest.main()
