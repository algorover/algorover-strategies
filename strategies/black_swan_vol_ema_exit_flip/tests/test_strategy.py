import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch
import json
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.model.enums import OrderSide

from strategies.black_swan_vol_ema_exit_flip import (
    BlackSwanVolEmaExitFlip,
    BlackSwanVolEmaExitFlipConfig,
)


class PackageTests(unittest.TestCase):
    def _strategy(self):
        config = BlackSwanVolEmaExitFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.9,
            max_equivalent_leverage=0.9,
        )
        strategy = BlackSwanVolEmaExitFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_config_constructs(self) -> None:
        config = BlackSwanVolEmaExitFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BlackSwanVolEmaExitFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 108)

    def test_advance_numeric_path(self) -> None:
        config = BlackSwanVolEmaExitFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ema_length=10,
            slow_ema_length=20,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BlackSwanVolEmaExitFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(2160):
            move = 800.0 if index % 50 == 0 else 5.0
            close += move
            open_ = close - move
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{open_:.2f}"),
                high=Price.from_str(f"{max(open_, close) + 50:.2f}"),
                low=Price.from_str(f"{min(open_, close) - 50:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("8"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=True)
            self.assertEqual(len(result), 4)
            for flag in result:
                self.assertIsInstance(flag, bool)
        self.assertTrue(strategy._fast.initialized)
        self.assertTrue(strategy._slow.initialized)

    def test_managed_sizing_caps_three_legs_and_reserved_exposure(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with patch(
            "strategies.black_swan_vol_ema_exit_flip.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        for gross, reserved in ((90.0, 0.0), (0.0, 90.0)):
            output = StringIO()
            with patch(
                "strategies.black_swan_vol_ema_exit_flip.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_opposite_entry_closes_then_waits_for_flat(self) -> None:
        strategy = self._strategy()
        strategy.instrument = object()
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: True,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: False,
        )
        bar = SimpleNamespace(bar_type=strategy.signal_bar_type, close=SimpleNamespace(as_double=lambda: 12.0))
        with (
            patch.object(BlackSwanVolEmaExitFlip, "portfolio", new_callable=PropertyMock, return_value=portfolio),
            patch.object(strategy, "_advance", return_value=(False, True, False, False)),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(bar)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, OrderSide.SELL)

    def test_marketplace_defaults_and_versions_are_consistent(self) -> None:
        root = Path(__file__).resolve().parents[1]
        preset = json.loads((root / "configs" / "default.json").read_text())
        self.assertEqual(preset["strategy"]["order_fraction"], 0.3)
        self.assertEqual(preset["strategy"]["max_total_exposure_fraction"], 0.9)


if __name__ == "__main__":
    unittest.main()
