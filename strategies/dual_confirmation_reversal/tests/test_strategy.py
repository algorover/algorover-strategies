import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_confirmation_reversal import (
    DualConfirmationReversal,
    DualConfirmationReversalConfig,
)
from strategies.dual_confirmation_reversal.strategy import _WilderRsi, _combine_signal


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class DualConfirmationReversalTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DualConfirmationReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            reversal_length=14,
            reversal_k_smoothing=1,
            reversal_d_length=3,
            reversal_level=50.0,
            rsi_length=14,
            stoch_length=14,
            stoch_k_smoothing=3,
            stoch_d_smoothing=3,
            top_band=80.0,
            low_band=20.0,
            reverse=False,
        )
        strategy = DualConfirmationReversal(config)
        self.assertEqual(strategy.config.reversal_k_smoothing, 1)
        self.assertFalse(strategy.config.reverse)

    def test_component_agreement_and_reverse_mapping(self):
        self.assertEqual(_combine_signal(1, 1, False), 1)
        self.assertEqual(_combine_signal(-1, -1, False), -1)
        self.assertEqual(_combine_signal(1, -1, False), 0)
        self.assertEqual(_combine_signal(1, 1, True), -1)

    def test_wilder_rsi_reaches_directional_extremes(self):
        rising = _WilderRsi(3)
        falling = _WilderRsi(3)
        rising_value = falling_value = None
        for value in (1.0, 2.0, 3.0, 4.0):
            rising_value = rising.update(value)
        for value in (4.0, 3.0, 2.0, 1.0):
            falling_value = falling.update(value)
        self.assertEqual(rising_value, 100.0)
        self.assertEqual(falling_value, 0.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualConfirmationReversalConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.low_band, config.top_band)
        self.assertGreaterEqual(config.warmup_days * 24, 32)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_confirmation_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualConfirmationReversal)
        self.assertIs(descriptor.config_cls, DualConfirmationReversalConfig)


if __name__ == "__main__":
    unittest.main()
