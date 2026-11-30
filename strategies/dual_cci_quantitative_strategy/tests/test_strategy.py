import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_cci_quantitative_strategy import (
    DualCciQuantitativeStrategy,
    DualCciQuantitativeStrategyConfig,
)
from strategies.dual_cci_quantitative_strategy.strategy import _cross_signals


class DualCciQuantitativeStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DualCciQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            mode_discrepancy=0,
            interval=0.015,
            average_length=20,
            lookback_length=20,
            direction=0,
            warmup_days=4,
        )
        strategy = DualCciQuantitativeStrategy(config)
        self.assertEqual(strategy.config.direction, 0)

    def test_signal_direction_matches_source_conditions(self):
        self.assertEqual(_cross_signals(1.0, -0.1, 2.0, 0.5), (True, False))
        self.assertEqual(_cross_signals(-1.0, 0.1, -2.0, -0.5), (False, True))
        self.assertEqual(_cross_signals(1.0, -0.1, 0.25, 0.5), (False, False))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_payload["instrument_id"])
        bar_type = BarType.from_str(strategy_payload["bar_type"])
        config = DualCciQuantitativeStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        DualCciQuantitativeStrategy(config)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))

    def test_discovery_resolves_exact_classes(self):
        descriptor = resolve_strategy(
            "dual_cci_quantitative_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualCciQuantitativeStrategyConfig)
        self.assertIs(descriptor.strategy_cls, DualCciQuantitativeStrategy)


if __name__ == "__main__":
    unittest.main()
