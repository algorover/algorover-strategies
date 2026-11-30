import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_adx_macd_ha_session_bracket_long import (
    BbRsiAdxMacdHaSessionBracketLong,
    BbRsiAdxMacdHaSessionBracketLongConfig,
)


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiAdxMacdHaSessionBracketLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        BbRsiAdxMacdHaSessionBracketLong(config)
        self.assertEqual(config.order_fraction, 0.3)

    def test_advance_synthetic_bars(self):
        config = self._config(
            bb_length=5,
            rsi_length=5,
            adx_length=5,
            macd_fast=3,
            macd_slow=5,
            macd_signal=3,
            warmup_days=10,
        )
        strategy = BbRsiAdxMacdHaSessionBracketLong(config)
        bar_type = config.bar_type
        price = 100.0
        for i in range(120):
            price += 0.1 if i % 4 else -0.05
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price - 0.05:.2f}"),
                high=Price.from_str(f"{price + 0.8:.2f}"),
                low=Price.from_str(f"{price - 0.8:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("10.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)

    def _managed_strategy(self):
        strategy = BbRsiAdxMacdHaSessionBracketLong(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_macd_ha_session_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_existing_or_reserved_exposure_rejects_new_entry(self):
        strategy = self._managed_strategy()
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bb_rsi_adx_macd_ha_session_bracket_long.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(
                payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
            )

    def test_minimum_and_rounding_failures_preserve_shared_codes(self):
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("1.501")
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_macd_ha_session_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")

        strategy.instrument.min_quantity = None
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_macd_ha_session_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_bracket_stop_and_target_are_real_reduce_only_controls(self):
        strategy = BbRsiAdxMacdHaSessionBracketLong(self._config())
        strategy._stop_price = 99.0
        strategy._take_profit_price = 101.0
        self.assertTrue(strategy._bracket_hit(100.0, 98.0))
        self.assertTrue(strategy._bracket_hit(102.0, 100.0))

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_adx_macd_ha_session_bracket_long",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiAdxMacdHaSessionBracketLong)


if __name__ == "__main__":
    unittest.main()
