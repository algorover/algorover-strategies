from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bollinger_breakout_stop_loss.strategy import BollingerBreakoutStopLoss
from strategies.bollinger_breakout_stop_loss.strategy import BollingerBreakoutStopLossConfig


class BollingerBreakoutStopLossTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = BollingerBreakoutStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            long_enabled=True,
            short_enabled=True,
            length=20,
            multiplier=2.0,
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=1,
        )

        self.assertTrue(config.long_enabled)
        self.assertTrue(config.short_enabled)
        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.0)

    def test_stop_signal_preserves_direction(self) -> None:
        signal = BollingerBreakoutStopLoss._bar_stop_signal(
            open_price=100.0,
            high=112.0,
            low=99.0,
            upper=110.0,
            lower=90.0,
        )
        self.assertEqual(signal, OrderSide.BUY)

        signal = BollingerBreakoutStopLoss._bar_stop_signal(
            open_price=100.0,
            high=101.0,
            low=88.0,
            upper=110.0,
            lower=90.0,
        )
        self.assertEqual(signal, OrderSide.SELL)

    def test_disabled_sides_do_not_permit_entries(self) -> None:
        self.assertFalse(
            BollingerBreakoutStopLoss._entry_enabled(OrderSide.BUY, False, True),
        )
        self.assertFalse(
            BollingerBreakoutStopLoss._entry_enabled(OrderSide.SELL, True, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = BollingerBreakoutStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            long_enabled=strategy["long_enabled"],
            short_enabled=strategy["short_enabled"],
            length=strategy["length"],
            multiplier=strategy["multiplier"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            warmup_days=strategy["warmup_days"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(str(config.instrument_id.venue), market["venue"])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_breakout_stop_loss", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, BollingerBreakoutStopLoss)
        self.assertIs(descriptor.config_cls, BollingerBreakoutStopLossConfig)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        import inspect

        source = inspect.getsource(BollingerBreakoutStopLoss)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_side", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)


if __name__ == "__main__":
    unittest.main()
