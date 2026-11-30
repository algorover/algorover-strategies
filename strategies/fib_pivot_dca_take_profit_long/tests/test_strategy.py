import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fib_pivot_dca_take_profit_long import FibPivotDcaTakeProfitLong
from strategies.fib_pivot_dca_take_profit_long import FibPivotDcaTakeProfitLongConfig
from strategies.fib_pivot_dca_take_profit_long.strategy import crossed_above
from strategies.fib_pivot_dca_take_profit_long.strategy import crossed_below
from strategies.fib_pivot_dca_take_profit_long.strategy import dca_signal_enabled
from strategies.fib_pivot_dca_take_profit_long.strategy import fib_entry_price


class FibPivotDcaTakeProfitLongTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = FibPivotDcaTakeProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            leverage=1.0,
            take_profit_pct=1.0,
            dca_when_below_pct=-1.0,
            fib_entry_level=1,
            pivot_length=60,
            order_quantity=1.0,
            warmup_days=8,
        )
        strategy = FibPivotDcaTakeProfitLong(config)

        self.assertEqual(config.fib_entry_level, 1)
        self.assertEqual(config.pivot_length, 60)
        self.assertIsInstance(strategy, FibPivotDcaTakeProfitLong)

    def test_fibonacci_level_mapping_matches_source(self) -> None:
        self.assertEqual(fib_entry_price(200.0, 100.0, 1), 0.0)
        self.assertEqual(fib_entry_price(200.0, 100.0, 2), 73.0)
        self.assertEqual(fib_entry_price(200.0, 100.0, 3), 200.0)
        self.assertEqual(fib_entry_price(200.0, 100.0, 6), 150.0)
        self.assertEqual(fib_entry_price(200.0, 100.0, 10), 227.0)

    def test_dca_gate_uses_negative_source_input_and_leverage(self) -> None:
        self.assertTrue(dca_signal_enabled(99.0, 100.0, 1, -1.0, 1.0))
        self.assertFalse(dca_signal_enabled(99.1, 100.0, 1, -1.0, 1.0))
        self.assertTrue(dca_signal_enabled(99.5, 100.0, 1, -1.0, 2.0))
        self.assertTrue(dca_signal_enabled(120.0, 100.0, 0, -1.0, 1.0))

    def test_cross_helpers_match_pine_strict_current_comparison(self) -> None:
        self.assertTrue(crossed_below(101.0, 100.0, 99.0, 100.0))
        self.assertFalse(crossed_below(99.0, 100.0, 98.0, 100.0))
        self.assertTrue(crossed_above(99.0, 100.0, 101.0, 100.0))
        self.assertFalse(crossed_above(101.0, 100.0, 102.0, 100.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = FibPivotDcaTakeProfitLongConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(int(config.pivot_length), 1)
        self.assertGreater(int(config.warmup_days), 0)


if __name__ == "__main__":
    unittest.main()
