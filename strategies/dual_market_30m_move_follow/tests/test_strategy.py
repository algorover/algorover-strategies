import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_market_30m_move_follow import DualMarket30mMoveFollow, DualMarket30mMoveFollowConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DualMarket30mMoveFollowConfig(
            signal_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            signal_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            trade_instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        strategy = DualMarket30mMoveFollow(config)
        self.assertEqual(strategy.config.move_threshold_pct, 0.1)


if __name__ == "__main__":
    unittest.main()
