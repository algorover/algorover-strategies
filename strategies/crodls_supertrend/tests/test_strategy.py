from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.crodls_supertrend as strategy_package
from strategies.crodls_supertrend.strategy import CrodlsSupertrend
from strategies.crodls_supertrend.strategy import CrodlsSupertrendConfig
from strategies.crodls_supertrend.strategy import SignalState
from strategies.crodls_supertrend.strategy import SupertrendState
from strategies.crodls_supertrend.strategy import signal_from_values


class CrodlsSupertrendRulesTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = CrodlsSupertrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.atr_period_1, 12)
        self.assertEqual(config.factor_1, 3.0)
        self.assertEqual(config.atr_period_2, 11)
        self.assertEqual(config.factor_2, 2.0)
        self.assertEqual(config.atr_period_3, 10)
        self.assertEqual(config.factor_3, 1.0)
        self.assertEqual(config.ema_length, 200)
        self.assertEqual(config.momentum_length, 13)
        self.assertEqual(config.stoch_length, 14)
        self.assertEqual(config.stoch_k_smoothing, 1)
        self.assertEqual(config.stoch_d_length, 3)

    def test_package_exposes_one_config_and_one_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [CrodlsSupertrendConfig])
        self.assertEqual(strategies, [CrodlsSupertrend])

    def test_long_requires_second_supertrend_and_one_other_uptrend(self) -> None:
        common = {
            "open_price": 101.0,
            "ema": 100.0,
            "momentum": 1.0,
            "k": 20.0,
            "bullish_cross": True,
            "bearish_cross": False,
        }
        self.assertEqual(signal_from_values((-1, -1, 1), **common), "LONG")
        self.assertEqual(signal_from_values((1, -1, -1), **common), "LONG")
        self.assertIsNone(signal_from_values((-1, 1, -1), **common))

    def test_short_preserves_direction_and_thresholds(self) -> None:
        self.assertEqual(
            signal_from_values(
                (1, 1, -1),
                open_price=99.0,
                ema=100.0,
                momentum=-1.0,
                k=80.0,
                bullish_cross=False,
                bearish_cross=True,
            ),
            "SHORT",
        )
        self.assertIsNone(
            signal_from_values(
                (1, 1, -1),
                open_price=99.0,
                ema=100.0,
                momentum=-1.0,
                k=70.0,
                bullish_cross=False,
                bearish_cross=True,
            )
        )

    def test_supertrend_waits_for_full_atr_window(self) -> None:
        state = SupertrendState(period=3, factor=1.0)
        self.assertIsNone(state.update(11.0, 9.0, 10.0))
        self.assertIsNone(state.update(12.0, 10.0, 11.0))
        self.assertEqual(state.update(13.0, 11.0, 12.0), 1)

    def test_signal_state_uses_signed_volume_delta(self) -> None:
        state = SignalState(
            ema_length=2,
            momentum_length=2,
            stoch_length=2,
            k_smoothing=1,
            d_length=1,
        )
        self.assertIsNone(state.update(high=10.0, low=8.0, close=9.0, volume=2.0))
        values = state.update(high=12.0, low=9.0, close=11.0, volume=3.0)
        assert values is not None
        self.assertEqual(values[1], 6.0)
        self.assertEqual(values[2], 75.0)

    def test_signal_state_applies_k_smoothing_before_d(self) -> None:
        state = SignalState(
            ema_length=2,
            momentum_length=2,
            stoch_length=2,
            k_smoothing=2,
            d_length=1,
        )
        self.assertIsNone(state.update(high=10.0, low=0.0, close=2.0, volume=1.0))
        self.assertIsNone(state.update(high=10.0, low=0.0, close=4.0, volume=1.0))
        values = state.update(high=10.0, low=0.0, close=8.0, volume=1.0)
        assert values is not None
        self.assertEqual(values[2], 60.0)


if __name__ == "__main__":
    unittest.main()
