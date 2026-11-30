import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_upper_break_tolerance_long import (
    BbUpperBreakToleranceLong,
    BbUpperBreakToleranceLongConfig,
)


def _bar(close: float, ts: int, spread: float = 20.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbUpperBreakToleranceLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbUpperBreakToleranceLong(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.trend_tolerance, 4)
        self.assertEqual(strategy.config.bb_mult, 1.9)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbUpperBreakToleranceLong(config)
        price = 50000.0
        for i in range(30):
            price += 120.0 if i % 4 == 0 else -30.0
            strategy._advance(_bar(price, (i + 1) * 86_400_000_000_000), trade=False)
        self.assertGreaterEqual(len(strategy._closes), 20)
        self.assertIsNotNone(strategy._prev_upper)

    def _managed_strategy(self):
        strategy = BbUpperBreakToleranceLong(self._config())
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
                "strategies.bb_upper_break_tolerance_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_break_tolerance_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_break_tolerance_long.strategy.sizing_snapshot",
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

    def test_shutdown_flattens_reduce_only(self):
        strategy = self._managed_strategy()
        cancelled = []
        closed = []
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs),
        )
        strategy.unsubscribe_bars = lambda bar_type: None
        strategy.on_stop()
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        self.assertEqual(
            closed,
            [(strategy.config.instrument_id, {"reduce_only": True})],
        )


if __name__ == "__main__":
    unittest.main()
