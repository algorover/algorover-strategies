import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.botvenko_ema_protection_flip import (
    BotvenkoEmaProtectionFlip,
    BotvenkoEmaProtectionFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BotvenkoEmaProtectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BotvenkoEmaProtectionFlip(config)
        self.assertEqual(strategy.config.histogram_period, 60)

    def test_advance_numeric_path(self) -> None:
        config = BotvenkoEmaProtectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            histogram_period=10,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BotvenkoEmaProtectionFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(200):
            close *= 1.0001
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 1:.2f}"),
                high=Price.from_str(f"{close + 2:.2f}"),
                low=Price.from_str(f"{close - 2:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 199:
                self.assertIsNotNone(result)
                self.assertIn("y", result)

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        config = BotvenkoEmaProtectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = BotvenkoEmaProtectionFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.botvenko_ema_protection_flip.strategy.sizing_snapshot",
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
                    "strategies.botvenko_ema_protection_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_loss_stop_uses_actual_entry_price(self) -> None:
        config = BotvenkoEmaProtectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.3,
        )
        strategy = BotvenkoEmaProtectionFlip(config)
        strategy._closes.append(91.0)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(is_long=True, is_short=False))
            strategy._closes[-1] = 93.0
            self.assertFalse(strategy._loss_exit_hit(is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
