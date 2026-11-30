import math
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.breakout_range_stance_flip import BreakoutRangeStanceFlip, BreakoutRangeStanceFlipConfig


def _bar(high: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{high - 10:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{high - 20:.1f}"),
        close=Price.from_str(f"{high - 5:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BreakoutRangeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BreakoutRangeStanceFlip(config)
        self.assertEqual(strategy.config.lookback, 4)

    def test_indicator_path_warms(self):
        config = BreakoutRangeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BreakoutRangeStanceFlip(config)
        for i in range(12):
            h = 50000.0 + math.sin(i / 2.0) * 500.0
            strategy._advance(_bar(h, i + 1), trade=False)

    def test_managed_sizing_counts_current_and_reserved_exposure(self):
        config = BreakoutRangeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BreakoutRangeStanceFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.breakout_range_stance_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 30.0)

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.breakout_range_stance_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_entry_price(self):
        config = BreakoutRangeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.3,
        )
        strategy = BreakoutRangeStanceFlip(config)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(87.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(89.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
