import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.td_demark_sequence import TdDemarkSequence, TdDemarkSequenceConfig
from strategies.td_demark_sequence.strategy import calculate_td_sequence


class TdDemarkSequenceTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = TdDemarkSequenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            comparison_lag=4,
            sequence_window=40,
            minimum_history=100,
            entry_level_1=9,
            entry_level_2=13,
            entry_level_3=22,
            exit_level=2,
            order_quantity=1.0,
            warmup_days=5,
        )
        strategy = TdDemarkSequence(config)
        self.assertEqual(strategy.config.comparison_lag, 4)
        self.assertEqual(strategy.config.entry_level_3, 22)

    def test_sequence_helper_matches_positive_and_negative_source_runs(self):
        rising = [float(index) for index in range(44)]
        falling = [float(100 - index) for index in range(44)]
        self.assertEqual(calculate_td_sequence(rising, 4, 40), 40)
        self.assertEqual(calculate_td_sequence(falling, 4, 40), -40)

    def test_sequence_helper_resets_on_equal_or_opposite_comparison(self):
        closes = [0.0] * 44
        closes[-2] = 2.0
        closes[-1] = 3.0
        self.assertEqual(calculate_td_sequence(closes, 4, 40), 2)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = TdDemarkSequenceConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertGreaterEqual(
            config.minimum_history,
            config.comparison_lag + config.sequence_window,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("td_demark_sequence", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, TdDemarkSequence)
        self.assertIs(descriptor.config_cls, TdDemarkSequenceConfig)


if __name__ == "__main__":
    unittest.main()
