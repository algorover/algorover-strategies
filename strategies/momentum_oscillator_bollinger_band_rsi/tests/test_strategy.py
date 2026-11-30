import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_oscillator_bollinger_band_rsi import (
    MomentumOscillatorBollingerBandRsi,
    MomentumOscillatorBollingerBandRsiConfig,
)
from strategies.momentum_oscillator_bollinger_band_rsi.strategy import _SignalState


def _bar(high: float, low: float, close: float) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10"),
        ts_event=1,
        ts_init=1,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MomentumOscillatorBollingerBandRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
            rsi_length=14,
            bb_length=20,
            bb_stddev=2.0,
            take_profit_pct=10.0,
            stop_loss_pct=25.0,
            cash_per_entry=1000.0,
            max_entries=50,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.max_entries, 50)

    def test_entry_and_rsi_exit_signals_preserve_source_direction(self):
        state = _SignalState(rsi_length=14, bb_length=20, bb_stddev=2.0)
        result = None
        for _ in range(20):
            result = state.update(100.0)
        result = state.update(50.0)
        self.assertEqual(result, (True, False))
        for close in range(60, 181, 10):
            result = state.update(float(close))
        self.assertIsNotNone(result)
        self.assertTrue(result[1])

    def test_fixed_take_profit_and_stop_loss_levels(self):
        strategy = MomentumOscillatorBollingerBandRsi(
            MomentumOscillatorBollingerBandRsiConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str(
                    "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
                ),
            )
        )
        strategy._reference_price = 100.0
        self.assertTrue(strategy._should_exit(_bar(111.0, 99.0, 105.0), False))
        self.assertTrue(strategy._should_exit(_bar(101.0, 74.0, 90.0), False))
        self.assertFalse(strategy._should_exit(_bar(109.0, 76.0, 100.0), False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"]
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = MomentumOscillatorBollingerBandRsiConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 1440, config.bb_length)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "momentum_oscillator_bollinger_band_rsi"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MomentumOscillatorBollingerBandRsi)
        self.assertIs(descriptor.config_cls, MomentumOscillatorBollingerBandRsiConfig)


if __name__ == "__main__":
    unittest.main()
