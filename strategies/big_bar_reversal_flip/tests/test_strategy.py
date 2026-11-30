import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.big_bar_reversal_flip import BigBarReversalFlip, BigBarReversalFlipConfig


def _bar(open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BigBarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BigBarReversalFlip(config)
        self.assertEqual(strategy.config.period, 10)

    def test_advance_synthetic_bars(self):
        config = BigBarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BigBarReversalFlip(config)
        for i in range(30):
            px = 100.0 + i
            strategy._advance(_bar(px, px + 5, px - 5, px + 1, i * 3_600_000_000), trade=False)

    def _managed_strategy(self):
        strategy = BigBarReversalFlip(BigBarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_rejects_filled_or_reserved_and_approves_flat(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.big_bar_reversal_flip.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.big_bar_reversal_flip.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_signal_reversal_closes_before_deferred_opposite_entry(self):
        strategy = self._managed_strategy()
        short_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
            is_flat=lambda _instrument: False,
        )
        with (
            patch.object(strategy, "_advance", return_value=((True, False))),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(BigBarReversalFlip, "portfolio", new_callable=PropertyMock, return_value=short_portfolio),
            patch.object(strategy, "cancel_all_orders"),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(_bar(100.0, 101.0, 99.0, 100.5, 1))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_reversal[0], OrderSide.BUY)

        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(strategy, "_advance", return_value=None),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(BigBarReversalFlip, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(_bar(100.0, 101.0, 99.0, 100.5, 2))
        enter.assert_called_once_with(OrderSide.BUY, 100.5)


if __name__ == "__main__":
    unittest.main()
