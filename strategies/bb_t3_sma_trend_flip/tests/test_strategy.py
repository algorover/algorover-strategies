import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_t3_sma_trend_flip import BbT3SmaTrendFlip, BbT3SmaTrendFlipConfig


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbT3SmaTrendFlipConfig(**values)

    def test_config_constructs(self) -> None:
        config = self._config()
        strategy = BbT3SmaTrendFlip(config)
        self.assertEqual(strategy.config.length, 3)

    def test_advance_numeric_path(self) -> None:
        config = self._config(
            length=5,
            fast_t3_length=8,
            slow_t3_length=12,
        )
        strategy = BbT3SmaTrendFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(80):
            close += 1.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 1:.2f}"),
                high=Price.from_str(f"{close + 5:.2f}"),
                low=Price.from_str(f"{close - 5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._sma.initialized)

    def _managed_strategy(self):
        strategy = BbT3SmaTrendFlip(self._config())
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
                "strategies.bb_t3_sma_trend_flip.strategy.sizing_snapshot",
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
                "strategies.bb_t3_sma_trend_flip.strategy.sizing_snapshot",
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
                "strategies.bb_t3_sma_trend_flip.strategy.sizing_snapshot",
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
