import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.ichimoku_kumo_twist_strategy import IchimokuKumoTwistStrategy
from strategies.ichimoku_kumo_twist_strategy import IchimokuKumoTwistStrategyConfig
from strategies.ichimoku_kumo_twist_strategy.strategy import _KumoTwistSignal


class KumoTwistTests(unittest.TestCase):
    def test_package_exports_one_concrete_config_and_strategy(self):
        self.assertTrue(issubclass(IchimokuKumoTwistStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(IchimokuKumoTwistStrategy, Strategy))

    def test_default_config_preserves_crypto_doubled_periods(self):
        config = IchimokuKumoTwistStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(
            (config.conversion_period, config.base_period, config.lagging_span_period),
            (20, 60, 120),
        )
        self.assertTrue(config.stop_entry)
        self.assertFalse(config.log_scaling)

    def test_drop_candles_and_bullish_twist(self):
        signal = _KumoTwistSignal(1, 2, 3, drop_candles=1, log_scaling=False)
        outputs = [
            signal.update(3.0, 1.0),
            signal.update(3.0, 1.0),
            signal.update(2.0, 0.0),
            signal.update(8.0, 7.0),
        ]
        self.assertEqual(outputs, [0, 0, -1, 1])

    def test_bearish_twist(self):
        signal = _KumoTwistSignal(1, 2, 3, drop_candles=0, log_scaling=False)
        outputs = [
            signal.update(8.0, 7.0),
            signal.update(9.0, 8.0),
            signal.update(2.0, 1.0),
        ]
        self.assertEqual(outputs, [0, 1, -1])

    def test_log_scaling_keeps_signal_direction(self):
        linear = _KumoTwistSignal(1, 2, 3, drop_candles=0, log_scaling=False)
        logarithmic = _KumoTwistSignal(1, 2, 3, drop_candles=0, log_scaling=True)
        bars = [(3.0, 1.0), (2.0, 1.0), (8.0, 7.0)]
        self.assertEqual(
            [linear.update(high, low) for high, low in bars],
            [logarithmic.update(high, low) for high, low in bars],
        )


if __name__ == "__main__":
    unittest.main()
