import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bressert_three_ten_daily_stance_flip import (
    BressertThreeTenDailyStanceFlip,
    BressertThreeTenDailyStanceFlipConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class BressertThreeTenDailyStanceFlipTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BressertThreeTenDailyStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BressertThreeTenDailyStanceFlip(config)
        self.assertEqual(strategy.config.signal_sma_length, 16)

    def test_advance_runs_without_exception(self) -> None:
        config = BressertThreeTenDailyStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=2,
            slow_ema_length=3,
            signal_sma_length=3,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BressertThreeTenDailyStanceFlip(config)
        closes = (100.0, 102.0, 101.0, 103.0, 105.0, 104.0, 106.0, 108.0)
        pos_sig = None
        for idx, close in enumerate(closes):
            pos_sig = strategy._advance(_bar(close, close - 1.0, close, idx + 1), trade=idx == len(closes) - 1)
        self.assertIn(pos_sig, (-1, 0, 1))

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        config = BressertThreeTenDailyStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = BressertThreeTenDailyStanceFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bressert_three_ten_daily_stance_flip.strategy.sizing_snapshot",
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
                    "strategies.bressert_three_ten_daily_stance_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_entry_price(self) -> None:
        config = BressertThreeTenDailyStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.3,
        )
        strategy = BressertThreeTenDailyStanceFlip(config)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(87.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(89.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
