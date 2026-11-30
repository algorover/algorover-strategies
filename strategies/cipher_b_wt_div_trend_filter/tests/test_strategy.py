import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cipher_b_wt_div_trend_filter import (
    CipherBWtDivTrendFilter,
    CipherBWtDivTrendFilterConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CipherBWtDivTrendFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CipherBWtDivTrendFilter(config)
        self.assertEqual(strategy.config.global_sma_length, 142)

    def test_regime_flags_use_prior_bar_sma(self):
        config = CipherBWtDivTrendFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            global_sma_length=2,
        )
        strategy = CipherBWtDivTrendFilter(config)
        strategy._filter_closes.extend([100.0, 101.0])
        strategy._prev_global_sma = 101.0
        strategy._global_sma.update_raw(100.0)
        strategy._global_sma.update_raw(104.0)

        bullish, bearish = strategy._regime_flags()

        self.assertFalse(bullish)
        self.assertTrue(bearish)
        self.assertEqual(strategy._prev_global_sma, 102.0)
