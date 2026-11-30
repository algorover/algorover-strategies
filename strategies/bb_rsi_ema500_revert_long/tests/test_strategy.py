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

from strategies.bb_rsi_ema500_revert_long import BbRsiEma500RevertLong, BbRsiEma500RevertLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=price,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiEma500RevertLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbRsiEma500RevertLong(config)
        self.assertEqual(strategy.config.ema_length, 500)
        self.assertEqual(strategy.config.allow_short, False)
        self.assertTrue(strategy.config.enable_stop_loss)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbRsiEma500RevertLong(config)
        for i in range(510):
            close = 100.0 + i * 0.05
            strategy._advance(_bar(close, i), trade=False)
        result = strategy._advance(_bar(90.0, 510), trade=True)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 4)

    def _managed_strategy(self):
        strategy = BbRsiEma500RevertLong(self._config())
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
                "strategies.bb_rsi_ema500_revert_long.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_ema500_revert_long.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_ema500_revert_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_positive_stop_control_is_enabled(self):
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        self.assertTrue(strategy.config.enable_stop_loss)
        self.assertTrue(strategy._stop_hit(long=True, high=100.0, low=98.0))

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_ema500_revert_long",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiEma500RevertLong)


if __name__ == "__main__":
    unittest.main()
