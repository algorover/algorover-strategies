import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.vwma_knn_mfi_adx import VwmaKnnMfiAdx, VwmaKnnMfiAdxConfig
from strategies.vwma_knn_mfi_adx.strategy import _WilderRma


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VwmaKnnMfiAdxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = VwmaKnnMfiAdx(config)
        self.assertEqual(strategy.config.knn_neighbors, 23)

    def test_pine_custom_rma_first_sample(self):
        rma = _WilderRma(4)
        self.assertAlmostEqual(rma.update(8.0), 2.0)
        self.assertAlmostEqual(rma.update(4.0), 2.5)


if __name__ == "__main__":
    unittest.main()
