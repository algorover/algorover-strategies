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

from strategies.breaker_zone_sma50_cross_flip import (
    BreakerZoneSma50CrossFlip,
    BreakerZoneSma50CrossFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    spread = 80.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + spread:.1f}"),
        low=Price.from_str(f"{close - spread:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("120.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BreakerZoneSma50CrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        self.assertEqual(config.sma_length, 50)

    def test_indicator_path_warms(self) -> None:
        config = BreakerZoneSma50CrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            breaker_length=5,
            sma_length=8,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BreakerZoneSma50CrossFlip(config)
        for i in range(30):
            close = 50000.0 + math.sin(i / 2.0) * 400.0
            signals = strategy._advance(_bar(close, i + 1), trade=True)
            if signals is not None:
                self.assertIn("long", signals)

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        config = BreakerZoneSma50CrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = BreakerZoneSma50CrossFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.breaker_zone_sma50_cross_flip.strategy.sizing_snapshot",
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
                    "strategies.breaker_zone_sma50_cross_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_entry_price(self) -> None:
        config = BreakerZoneSma50CrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.3,
        )
        strategy = BreakerZoneSma50CrossFlip(config)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(91.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(93.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
