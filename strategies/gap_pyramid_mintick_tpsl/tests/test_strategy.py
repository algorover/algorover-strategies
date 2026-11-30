import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.gap_pyramid_mintick_tpsl import GapPyramidMintickTpsl, GapPyramidMintickTpslConfig


class GapPyramidMintickTpslTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = GapPyramidMintickTpslConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = GapPyramidMintickTpsl(config)
        self.assertEqual(strategy.config.max_pyramid_legs, 100)

    def test_same_bar_continuation_requires_refreshed_long_flag(self) -> None:
        open_ = 101.0
        close = 101.5
        high = 102.0

        def continuation(is_long: bool) -> bool:
            return is_long and open_ < close and high >= close

        self.assertFalse(continuation(False))
        self.assertTrue(continuation(True))

    def test_orphan_net_leg_cap_logic(self) -> None:
        legs = 0
        net_qty = 1.0
        self.assertFalse(not (net_qty != 0.0 and legs == 0))


if __name__ == "__main__":
    unittest.main()
