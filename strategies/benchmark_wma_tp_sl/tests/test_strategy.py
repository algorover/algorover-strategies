import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.benchmark_wma_tp_sl import BenchmarkWmaTpSl, BenchmarkWmaTpSlConfig
from strategies.benchmark_wma_tp_sl.strategy import is_rising, wma_last


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BenchmarkWmaTpSlConfig(
            support_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            support_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trade_instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BenchmarkWmaTpSl(config)
        self.assertEqual(strategy.config.support_length, 200)

    def test_wma_and_rising_helpers(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(wma_last(values, 3), 4.3333333333, places=4)
        self.assertTrue(is_rising([1.0, 2.0, 3.0, 4.0, 5.0], 3))

    def _managed_strategy(self) -> BenchmarkWmaTpSl:
        config = BenchmarkWmaTpSlConfig(
            support_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            support_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trade_instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
            rising_length=1,
        )
        strategy = BenchmarkWmaTpSl(config)
        strategy.trade_instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_existing_or_reserved_trade_exposure_rejects_opening(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.benchmark_wma_tp_sl.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_flat_managed_entry_sizes_on_trade_contract_and_multiplier(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.benchmark_wma_tp_sl.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_reversal_closes_before_opening_the_opposite_side(self):
        strategy = self._managed_strategy()
        strategy._wma_history.extend((3.0, 2.0))
        bar = SimpleNamespace(
            bar_type=strategy.config.support_bar_type,
            high=SimpleNamespace(as_double=lambda: 2.0),
            low=SimpleNamespace(as_double=lambda: 2.0),
            close=SimpleNamespace(as_double=lambda: 2.0),
        )
        long_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: True,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: False,
        )
        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(BenchmarkWmaTpSl, "portfolio", new_callable=PropertyMock, return_value=long_portfolio),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter", return_value=True) as enter,
        ):
            strategy._on_support_bar(bar)
            close.assert_called_once_with(strategy.config.trade_instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertEqual(strategy._pending_reversal_side, OrderSide.SELL)

        with (
            patch.object(BenchmarkWmaTpSl, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy, "_enter", return_value=True) as enter,
        ):
            strategy._on_support_bar(bar)
        enter.assert_called_once_with(OrderSide.SELL)
        self.assertIsNone(strategy._pending_reversal_side)


if __name__ == "__main__":
    unittest.main()
