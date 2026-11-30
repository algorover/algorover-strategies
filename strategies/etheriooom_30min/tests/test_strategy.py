from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.etheriooom_30min import Etheriooom30Min
from strategies.etheriooom_30min import Etheriooom30MinConfig
from strategies.etheriooom_30min.strategy import PineEma
from strategies.etheriooom_30min.strategy import SignalEngine
from strategies.etheriooom_30min.strategy import StochasticScalp


def create_engine() -> SignalEngine:
    """Return a signal engine configured with the order-affecting FMZ defaults."""
    return SignalEngine(
        adx_length=19,
        adx_threshold=16.0,
        range_period=35,
        range_multiplier=0.2,
        jma_length=31,
        macd_fast_length=13,
        macd_slow_length=19,
        macd_signal_length=19,
        ma_length=61,
        volume_length=61,
        volume_trigger=1.1,
        rsi_length=50,
        mfi_length=58,
        stochastic_length=12,
        stochastic_smoothing=72,
        stochastic_lower=42.0,
        stochastic_upper=67.0,
        take_profit_pct=1.9,
        stop_loss_pct=8.1,
    )


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_complete_simple_average_seed(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_stochastic_crosses_preserve_source_directions(self) -> None:
        downward = StochasticScalp(1, 1, 42.0, 67.0)
        self.assertEqual(downward.update(80.0, 100.0, 0.0), (False, False))
        self.assertEqual(downward.update(60.0, 100.0, 0.0), (True, False))

        upward = StochasticScalp(1, 1, 42.0, 67.0)
        self.assertEqual(upward.update(30.0, 100.0, 0.0), (False, False))
        self.assertEqual(upward.update(50.0, 100.0, 0.0), (False, True))


class SignalEngineTest(unittest.TestCase):
    def test_long_target_and_stop_preserve_source_percentages(self) -> None:
        target_engine = create_engine()
        target_engine.record_entry("LONG", 100.0)
        target = target_engine.update(101.9, 99.0, 100.0, 100.0)
        self.assertEqual(target.exit_reason, "TAKE_PROFIT")

        stop_engine = create_engine()
        stop_engine.record_entry("LONG", 100.0)
        stop = stop_engine.update(101.0, 91.9, 100.0, 100.0)
        self.assertEqual(stop.exit_reason, "STOP_LOSS")

    def test_short_target_and_stop_preserve_source_percentages(self) -> None:
        target_engine = create_engine()
        target_engine.record_entry("SHORT", 100.0)
        target = target_engine.update(101.0, 98.1, 100.0, 100.0)
        self.assertEqual(target.exit_reason, "TAKE_PROFIT")

        stop_engine = create_engine()
        stop_engine.record_entry("SHORT", 100.0)
        stop = stop_engine.update(108.1, 99.0, 100.0, 100.0)
        self.assertEqual(stop.exit_reason, "STOP_LOSS")

    def test_stop_has_priority_when_both_levels_are_crossed(self) -> None:
        engine = create_engine()
        engine.record_entry("LONG", 100.0)
        decision = engine.update(102.0, 91.0, 100.0, 100.0)
        self.assertEqual(decision.exit_reason, "STOP_LOSS")


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = Etheriooom30MinConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_length, 19)
        self.assertEqual(config.adx_threshold, 16.0)
        self.assertEqual(config.range_period, 35)
        self.assertEqual(config.range_multiplier, 0.2)
        self.assertEqual(config.jma_length, 31)
        self.assertEqual((config.macd_fast_length, config.macd_slow_length), (13, 19))
        self.assertEqual(config.macd_signal_length, 19)
        self.assertEqual((config.ma_length, config.volume_length), (61, 61))
        self.assertEqual(config.volume_trigger, 1.1)
        self.assertEqual(config.rsi_length, 50)
        self.assertEqual(config.mfi_length, 58)
        self.assertEqual((config.stochastic_length, config.stochastic_smoothing), (12, 72))
        self.assertEqual((config.stochastic_lower, config.stochastic_upper), (42.0, 67.0))
        self.assertEqual((config.take_profit_pct, config.stop_loss_pct), (1.9, 8.1))
        self.assertEqual(config.warmup_days, 3)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source 30-minute timeframe"):
            Etheriooom30Min(
                Etheriooom30MinConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )


if __name__ == "__main__":
    unittest.main()
