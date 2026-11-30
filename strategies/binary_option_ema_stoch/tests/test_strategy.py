import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.binary_option_ema_stoch import BinaryOptionEmaStoch, BinaryOptionEmaStochConfig
from strategies.binary_option_ema_stoch.strategy import _SignalState


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BinaryOptionEmaStochConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            stoch_length=14,
            stoch_smooth_k=1,
            stoch_smooth_d=3,
            ema_high_length=4,
            ema_low_length=4,
            ema_close_length=21,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
        )
        strategy = BinaryOptionEmaStoch(config)
        self.assertEqual(strategy.config.stoch_length, 14)
        self.assertEqual(strategy.config.ema_close_length, 21)

    def test_signal_helper_preserves_long_and_short_direction(self) -> None:
        state = _SignalState(
            stoch_length=2,
            stoch_smooth_k=1,
            stoch_smooth_d=1,
            ema_high_length=2,
            ema_low_length=2,
            ema_close_length=2,
        )
        self.assertEqual(state.update(open_=10.0, high=11.0, low=9.0, close=10.0), 0)
        self.assertEqual(state.update(open_=7.5, high=8.0, low=6.0, close=6.5), 1)
        self.assertEqual(state.update(open_=13.0, high=14.0, low=12.0, close=13.5), -1)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = BinaryOptionEmaStochConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24 * 20, config.ema_close_length)

    def _managed_strategy(self):
        config = BinaryOptionEmaStochConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BinaryOptionEmaStoch(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_caps_current_equity_and_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.binary_option_ema_stoch.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.binary_option_ema_stoch.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_reversal_closes_reduce_only_then_waits_for_flat(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._close_for_reversal(1)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, 1)

        not_flat = SimpleNamespace(is_flat=lambda _instrument: False)
        with (
            patch.object(BinaryOptionEmaStoch, "portfolio", new_callable=PropertyMock, return_value=not_flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(10.0))
        enter.assert_not_called()

        flat = SimpleNamespace(is_flat=lambda _instrument: True)
        with (
            patch.object(BinaryOptionEmaStoch, "portfolio", new_callable=PropertyMock, return_value=flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertTrue(strategy._process_pending_side(10.0))
        enter.assert_called_once_with(1, 10.0)
        self.assertEqual(strategy._pending_side, 0)


if __name__ == "__main__":
    unittest.main()
