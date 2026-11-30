import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bb_rsi_macd_reverse_breakout_flip import (
    BbRsiMacdReverseBreakoutFlip,
    BbRsiMacdReverseBreakoutFlipConfig,
)


class BbRsiMacdReverseBreakoutFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = self._config()
        self.strategy = BbRsiMacdReverseBreakoutFlip(self.config)

    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiMacdReverseBreakoutFlipConfig(**values)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.bb_length, 20)
        self.assertEqual(self.config.rsi_length, 14)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(40):
            close = 50000.0 + i * 150.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 200:.2f}"),
                low=Price.from_str(f"{close - 200:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 7_200_000_000_000,
                ts_init=ts + i * 7_200_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if i >= 26:
                self.assertTrue(result is None or isinstance(result, tuple))
        self.assertTrue(self.strategy._macd.initialized)

    def _managed_strategy(self):
        strategy = BbRsiMacdReverseBreakoutFlip(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_macd_reverse_breakout_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_macd_reverse_breakout_flip.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(ValueError("precision rejected"))
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_macd_reverse_breakout_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_real_loss_stop_is_positive(self):
        strategy = self._managed_strategy()
        self.assertGreater(strategy.config.stop_loss_pct, 0.0)

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_macd_reverse_breakout_flip",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiMacdReverseBreakoutFlip)


if __name__ == "__main__":
    unittest.main()
