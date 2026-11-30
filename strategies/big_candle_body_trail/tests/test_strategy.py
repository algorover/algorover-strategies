import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.model.enums import OrderSide

from strategies.big_candle_body_trail import BigCandleBodyTrail, BigCandleBodyTrailConfig


def _bar(open_: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.1f}"),
        high=Price.from_str(f"{max(open_, close):.1f}"),
        low=Price.from_str(f"{min(open_, close):.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(1),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BigCandleBodyTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BigCandleBodyTrail(config)
        self.assertEqual(strategy.config.initial_stop_pct, 0.02)

    def test_big_body_uses_latest_five_prior_bars(self):
        config = BigCandleBodyTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BigCandleBodyTrail(config)
        bodies = [1.0, 1.0, 1.0, 1.0, 1.0, 50.0]
        for i, (o, c) in enumerate([(100.0, 100.0 + b) for b in bodies]):
            strategy._update_body(_bar(o, c, i + 1))
        bullish, bearish = strategy._update_body(_bar(200.0, 260.0, 7))
        self.assertTrue(bullish)
        self.assertFalse(bearish)

    def _managed_strategy(self):
        strategy = BigCandleBodyTrail(BigCandleBodyTrailConfig(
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

    def test_managed_sizing_rejects_filled_or_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.big_candle_body_trail.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.big_candle_body_trail.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_opposite_signal_closes_then_defers_entry_until_flat(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._close_for_reversal(OrderSide.BUY)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, OrderSide.BUY)

        not_flat = SimpleNamespace(is_flat=lambda _instrument: False)
        with (
            patch.object(BigCandleBodyTrail, "portfolio", new_callable=PropertyMock, return_value=not_flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(100.0))
        enter.assert_not_called()

        flat = SimpleNamespace(is_flat=lambda _instrument: True)
        with (
            patch.object(BigCandleBodyTrail, "portfolio", new_callable=PropertyMock, return_value=flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertTrue(strategy._process_pending_side(100.0))
        enter.assert_called_once_with(OrderSide.BUY, 100.0)
        self.assertIsNone(strategy._pending_side)


if __name__ == "__main__":
    unittest.main()
