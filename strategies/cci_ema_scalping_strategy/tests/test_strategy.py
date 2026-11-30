import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.cci_ema_scalping_strategy import (
    CciEmaScalpingStrategy,
    CciEmaScalpingStrategyConfig,
)
from strategies.cci_ema_scalping_strategy.strategy import (
    _CommodityChannelIndex,
    _MovingAverage,
    _signal_state,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CciEmaScalpingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            exponential=True,
            short_ma_period=10,
            medium_ma_period=21,
            long_ma_period=50,
            cci_period=200,
            take_profit_ticks=1000,
            stop_loss_ticks=200,
            trailing_stop_ticks=200,
            trailing_offset_ticks=0,
        )
        strategy = CciEmaScalpingStrategy(config)
        self.assertTrue(strategy.config.exponential)
        self.assertEqual(strategy.config.cci_period, 200)
        self.assertEqual(strategy.config.take_profit_ticks, 1000)
        self.assertEqual(strategy.config.stop_loss_ticks, 200)
        self.assertEqual(strategy.config.trailing_stop_ticks, 200)
        self.assertEqual(strategy.config.trailing_offset_ticks, 0)

    def test_signal_direction_and_exit_lifecycle_match_source(self):
        self.assertEqual(
            _signal_state(12.0, 11.0, 10.0, 0.1),
            (OrderSide.BUY, False, True),
        )
        self.assertEqual(
            _signal_state(8.0, 9.0, 10.0, -0.1),
            (OrderSide.SELL, True, False),
        )
        self.assertEqual(_signal_state(10.0, 10.0, 9.0, 1.0), (None, False, False))
        self.assertEqual(_signal_state(12.0, 11.0, 10.0, 0.0), (None, False, True))

    def test_moving_average_modes_seed_from_period_mean(self):
        ema = _MovingAverage(3, exponential=True)
        sma = _MovingAverage(3, exponential=False)
        for close in (1.0, 2.0, 3.0):
            ema.update(close)
            sma.update(close)
        self.assertEqual(ema.value, 2.0)
        self.assertEqual(sma.value, 2.0)
        ema.update(4.0)
        sma.update(4.0)
        self.assertEqual(ema.value, 3.0)
        self.assertEqual(sma.value, 3.0)

    def test_cci_uses_close_and_strict_warmup(self):
        cci = _CommodityChannelIndex(3)
        cci.update(100.0)
        cci.update(100.0)
        self.assertFalse(cci.initialized)
        cci.update(100.0)
        self.assertEqual(cci.value, 0.0)
        cci.update(103.0)
        self.assertAlmostEqual(cci.value, 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        descriptor = resolve_strategy("cci_ema_scalping_strategy", strategies_root=Path(__file__).resolve().parents[2])
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertIsInstance(config, CciEmaScalpingStrategyConfig)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.cci_period)
        self.assertLess(config.short_ma_period, config.medium_ma_period)
        self.assertLess(config.medium_ma_period, config.long_ma_period)

    def test_package_discovery_exposes_exact_classes(self):
        descriptor = resolve_strategy("cci_ema_scalping_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, CciEmaScalpingStrategy)
        self.assertIs(descriptor.config_cls, CciEmaScalpingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
