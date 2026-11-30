import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.kalman_ratio_mean_revert import KalmanRatioMeanRevert, KalmanRatioMeanRevertConfig
from strategies.kalman_ratio_mean_revert.strategy import roc_pct


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KalmanRatioMeanRevertConfig(
            context_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            context_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            trade_instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = KalmanRatioMeanRevert(config)
        self.assertEqual(strategy.config.stdev_length, 20)

    def test_roc_pct(self) -> None:
        self.assertAlmostEqual(roc_pct(110.0, 100.0), 10.0)


if __name__ == "__main__":
    unittest.main()
