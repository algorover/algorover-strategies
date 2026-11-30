import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ha_price_action_pu8ik import HaPriceActionPu8ikConfig, HaPriceActionPu8ik


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = HaPriceActionPu8ikConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        HaPriceActionPu8ik(config)



if __name__ == "__main__":
    unittest.main()
