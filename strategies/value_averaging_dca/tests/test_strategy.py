from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.value_averaging_dca.strategy import ValueAveragingDCAConfig
from strategies.value_averaging_dca.strategy import ValueAveragingDCAStrategy
from strategies.value_averaging_dca.strategy import adjust_float
from strategies.value_averaging_dca.strategy import calculate_value_averaging_order


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


class ValueAveragingDCATests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = ValueAveragingDCAConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE)
        strategy = ValueAveragingDCAStrategy(config)

        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(config.money_every_month, 5000.0)
        self.assertEqual(config.invest_interval_minutes, 15)
        self.assertEqual(config.slide_price, 0.05)
        self.assertEqual(config.warmup_days, 0)

    def test_adjust_float_matches_javascript_floor_for_both_signs(self) -> None:
        self.assertEqual(adjust_float(1.2349), 1.234)
        self.assertEqual(adjust_float(-1.2341), -1.235)

    def test_value_gap_buys_when_position_is_below_target(self) -> None:
        order = calculate_value_averaging_order(
            current_price=400.0,
            current_quantity=0.0,
            invest_count=1,
            money_every_month=72000.0,
            invest_interval_minutes=60,
            slide_price=0.0,
        )

        self.assertIsNotNone(order)
        assert order is not None
        self.assertEqual(order.side, "buy")
        self.assertEqual(order.quote_delta, 100.0)
        self.assertEqual(order.quantity, 0.25)

    def test_value_gap_sells_when_position_is_above_target(self) -> None:
        order = calculate_value_averaging_order(
            current_price=1000.0,
            current_quantity=1.0,
            invest_count=3,
            money_every_month=72000.0,
            invest_interval_minutes=60,
            slide_price=0.0,
        )

        self.assertIsNotNone(order)
        assert order is not None
        self.assertEqual(order.side, "sell")
        self.assertEqual(order.quote_delta, -700.0)
        self.assertEqual(order.quantity, 0.7)

    def test_source_defaults_produce_the_expected_first_instruction(self) -> None:
        order = calculate_value_averaging_order(
            current_price=100.0,
            current_quantity=0.0,
            invest_count=1,
            money_every_month=5000.0,
            invest_interval_minutes=15,
            slide_price=0.05,
        )

        self.assertIsNotNone(order)
        assert order is not None
        self.assertEqual(order.side, "buy")
        self.assertEqual(order.quote_delta, 1.736)
        self.assertEqual(order.quantity, 0.017)
        self.assertEqual(order.price, 100.05)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = ValueAveragingDCAConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            signal_bar_spec=values["signal_bar_spec"],
            money_every_month=values["money_every_month"],
            invest_interval_minutes=values["invest_interval_minutes"],
            slide_price=values["slide_price"],
            warmup_days=values["warmup_days"],
        )

        self.assertGreater(config.money_every_month, 0.0)
        self.assertGreater(config.invest_interval_minutes, 0)
        self.assertGreaterEqual(config.slide_price, 0.0)
        self.assertEqual(
            str(config.bar_type),
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        self.assertIsNotNone(resolve_strategy("value_averaging_dca", strategies_root=Path(__file__).resolve().parents[2]))


if __name__ == "__main__":
    unittest.main()
