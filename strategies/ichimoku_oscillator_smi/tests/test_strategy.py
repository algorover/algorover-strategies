"""Focused tests for the Ichimoku Oscillator with SMI strategy."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_oscillator_smi.strategy import _IndicatorState
from strategies.ichimoku_oscillator_smi.strategy import _PineEma
from strategies.ichimoku_oscillator_smi.strategy import IchimokuOscillatorSmiConfig
from strategies.ichimoku_oscillator_smi.strategy import direction_signal


class SignalTests(unittest.TestCase):
    def test_source_default_config_is_constructible(self) -> None:
        config = IchimokuOscillatorSmiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            percent_k_length=21,
            percent_d_length=9,
        )
        self.assertEqual(config.percent_k_length, 21)
        self.assertEqual(config.percent_d_length, 9)

    def test_long_requires_positive_io_and_smi_above_signal(self) -> None:
        self.assertEqual(direction_signal(io=0.5, smi=12.0, smi_signal=11.0), "LONG")
        self.assertIsNone(direction_signal(io=-0.5, smi=12.0, smi_signal=11.0))

    def test_short_requires_negative_io_and_smi_below_signal(self) -> None:
        self.assertEqual(direction_signal(io=-0.5, smi=-12.0, smi_signal=-11.0), "SHORT")
        self.assertIsNone(direction_signal(io=0.5, smi=-12.0, smi_signal=-11.0))

    def test_equal_smi_values_do_not_emit_a_signal(self) -> None:
        self.assertIsNone(direction_signal(io=1.0, smi=5.0, smi_signal=5.0))


class IndicatorTests(unittest.TestCase):
    def test_pine_ema_uses_first_value_seed_then_recursive_updates(self) -> None:
        ema = _PineEma(3)
        self.assertEqual(ema.update(1.0), 1.0)
        self.assertEqual(ema.update(2.0), 1.5)
        self.assertEqual(ema.update(3.0), 2.25)

    def test_flat_market_produces_no_direction(self) -> None:
        state = _IndicatorState(percent_k_length=21, percent_d_length=9)
        signals = [
            state.update(open_price=100.0, high=100.0, low=100.0, close=100.0)
            for _ in range(80)
        ]
        self.assertTrue(all(signal is None for signal in signals))


class RecommendedPresetTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = IchimokuOscillatorSmiConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            percent_k_length=strategy["percent_k_length"],
            percent_d_length=strategy["percent_d_length"],
            quantity=strategy["quantity"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 52)


if __name__ == "__main__":
    unittest.main()
