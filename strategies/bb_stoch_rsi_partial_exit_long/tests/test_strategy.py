import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_stoch_rsi_partial_exit_long import (
    BbStochRsiPartialExitLong,
    BbStochRsiPartialExitLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(50),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbStochRsiPartialExitLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbStochRsiPartialExitLong(config)
        self.assertEqual(strategy.config.partial_exit_pct, 50.0)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbStochRsiPartialExitLong(config)
        for i in range(40):
            state = strategy._advance(_bar(50000.0 - i * 5.0, i + 1), trade=True)
        self.assertIsNotNone(state)

    def _managed_strategy(self):
        strategy = BbStochRsiPartialExitLong(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_exposure_snapshot_rejects_existing_position(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_rsi_partial_exit_long.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_exposure_snapshot_rejects_reserved_opening_order(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_rsi_partial_exit_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_managed_sizing_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_rsi_partial_exit_long.strategy.sizing_snapshot",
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

    def test_partial_exit_caps_to_actual_position_and_is_reduce_only(self):
        strategy = self._managed_strategy()
        strategy._entry_qty = 10.0
        submitted = []
        strategy.submit_order = lambda order: submitted.append(order)
        cache = SimpleNamespace(
            positions_open=lambda **kwargs: [SimpleNamespace(quantity=Quantity.from_int(3))],
        )
        factory = SimpleNamespace(market=Mock(return_value="order"))
        with (
            patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache),
            patch.object(type(strategy), "order_factory", new_callable=PropertyMock, return_value=factory),
        ):
            strategy._partial_close(50.0)
        self.assertEqual(submitted, ["order"])
        kwargs = factory.market.call_args.kwargs
        self.assertEqual(kwargs["order_side"], OrderSide.SELL)
        self.assertEqual(kwargs["quantity"].as_double(), 3.0)
        self.assertTrue(kwargs["reduce_only"])


if __name__ == "__main__":
    unittest.main()
