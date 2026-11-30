import math
import json
import unittest
from pathlib import Path
from typing import get_type_hints
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.config import PositiveFloat

from algorover_backtest_core.discovery import instantiate_config_class

from strategies.close_sma_pct_gap_stance_flip import (
    CloseSmaPctGapStanceFlip,
    CloseSmaPctGapStanceFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_reversal_cancels_old_opening_but_keeps_pending_exit(self) -> None:
        config = CloseSmaPctGapStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloseSmaPctGapStanceFlip(config)
        opening = SimpleNamespace(is_reduce_only=False, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False)
        exit_order = SimpleNamespace(is_reduce_only=True, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False)
        cache = SimpleNamespace(orders_open=lambda **_: [opening, exit_order], orders_inflight=lambda **_: [opening])
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "cancel_order") as cancel:
            self.assertTrue(strategy._has_pending(-1))
        cancel.assert_called_once_with(opening)

    def test_default_preset_discovery_resolves_config_annotations(self) -> None:
        values = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text(encoding="utf-8"))["strategy"]
        self.assertIs(get_type_hints(CloseSmaPctGapStanceFlipConfig, include_extras=True)["buy_zone"], PositiveFloat)
        config = instantiate_config_class(CloseSmaPctGapStanceFlipConfig, values)
        self.assertIsInstance(config.instrument_id, InstrumentId)
        self.assertIsInstance(config.bar_type, BarType)

    def test_reversal_closes_before_opening(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = CloseSmaPctGapStanceFlip(CloseSmaPctGapStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        state = {"short": True}
        portfolio = SimpleNamespace(
            is_net_long=lambda _: False, is_net_short=lambda _: state["short"],
        )
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=1), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            state["short"] = False
            strategy.on_bar(bar)
            enter.assert_called_once_with(OrderSide.BUY, 100.0)

    def test_config_constructs(self) -> None:
        config = CloseSmaPctGapStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        self.assertEqual(config.sma_length, 14)

    def test_indicator_path_warms(self) -> None:
        config = CloseSmaPctGapStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            sma_length=5,
        )
        strategy = CloseSmaPctGapStanceFlip(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.5) * 800.0
            result = strategy._advance(close, trade=i >= 4)
            if i < 4:
                self.assertIsNone(result)
            else:
                self.assertIn(result, (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
