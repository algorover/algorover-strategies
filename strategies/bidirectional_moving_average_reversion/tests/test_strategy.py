from __future__ import annotations

import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

import strategies.bidirectional_moving_average_reversion as package
from strategies.bidirectional_moving_average_reversion.strategy import (
    BidirectionalMovingAverageReversion,
)
from strategies.bidirectional_moving_average_reversion.strategy import (
    BidirectionalMovingAverageReversionConfig,
)
from strategies.bidirectional_moving_average_reversion.strategy import equity_position_quantity
from strategies.bidirectional_moving_average_reversion.strategy import moving_average_levels
from strategies.bidirectional_moving_average_reversion.strategy import simple_average


class BidirectionalMovingAverageReversionTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = BidirectionalMovingAverageReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.2,
            max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.long_ma_period, 3)
        self.assertEqual(config.short_ma_period, 3)
        self.assertEqual(config.closing_ma_period, 3)
        self.assertEqual(config.long_shift, 0.96)
        self.assertEqual(config.short_shift, 1.04)
        self.assertEqual(config.closing_multiplier, 1.0)
        self.assertEqual(config.long_lot_percent, 10.0)
        self.assertEqual(config.short_lot_percent, 10.0)
        self.assertEqual(config.warmup_days, 1)

    def test_sma_levels_match_shifted_ohlc4_source_formulas(self):
        self.assertIsNone(simple_average([100.0, 101.0], 3))
        levels = moving_average_levels(
            [96.0, 99.0, 105.0],
            long_period=3,
            short_period=3,
            closing_period=3,
            long_shift=0.96,
            short_shift=1.04,
            closing_multiplier=1.0,
        )

        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.long_average, 100.0)
        self.assertEqual(levels.short_average, 100.0)
        self.assertEqual(levels.closing_average, 100.0)
        self.assertEqual(levels.long_entry, 96.0)
        self.assertEqual(levels.short_entry, 104.0)

    def test_equity_sizing_matches_source_lot_percent(self):
        self.assertEqual(
            equity_position_quantity(equity=10000.0, lot_percent=10.0, close=100.0),
            10.0,
        )
        self.assertEqual(
            equity_position_quantity(equity=0.0, lot_percent=10.0, close=100.0),
            0.0,
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = BidirectionalMovingAverageReversionConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])

    def test_managed_entry_sizing_enforces_total_long_short_envelope(self):
        strategy = BidirectionalMovingAverageReversion(BidirectionalMovingAverageReversionConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.2,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
            make_price=lambda value: value,
        )
        output = StringIO()
        with patch(
            "strategies.bidirectional_moving_average_reversion.strategy.sizing_snapshot",
            return_value=(10000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._entry_quantity(price=100.0, lot_percent=10.0)
        self.assertEqual(quantity.as_double(), 10.0)
        self.assertEqual(
            json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
            "order_sizing.approved",
        )

        output = StringIO()
        with patch(
            "strategies.bidirectional_moving_average_reversion.strategy.sizing_snapshot",
            return_value=(10000.0, 10000.0, 10000.0),
        ), redirect_stdout(output):
            self.assertIsNone(strategy._entry_quantity(price=100.0, lot_percent=10.0))
        self.assertEqual(
            json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
            "order_sizing.rejected",
        )

    def test_open_position_only_submits_reduce_only_exit_not_opposite_entry(self):
        strategy = BidirectionalMovingAverageReversion(BidirectionalMovingAverageReversionConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.2,
            max_equivalent_leverage=1.0,
            long_ma_period=1,
            short_ma_period=1,
            closing_ma_period=1,
        ))
        strategy.instrument = SimpleNamespace()
        position = SimpleNamespace(is_long=True, quantity=SimpleNamespace(as_double=lambda: 2.0))
        cache = SimpleNamespace(positions_open=lambda **_kwargs: [position])
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            open=SimpleNamespace(as_double=lambda: 99.0),
            high=SimpleNamespace(as_double=lambda: 101.0),
            low=SimpleNamespace(as_double=lambda: 98.0),
            close=SimpleNamespace(as_double=lambda: 100.0),
        )
        with (
            patch.object(BidirectionalMovingAverageReversion, "cache", new_callable=PropertyMock, return_value=cache),
            patch.object(strategy, "cancel_all_orders"),
            patch.object(strategy, "_submit_limit") as submit,
        ):
            strategy.on_bar(bar)
        submit.assert_called_once_with(OrderSide.SELL, 2.0, 99.5, reduce_only=True)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [BidirectionalMovingAverageReversionConfig])
        self.assertEqual(strategies, [BidirectionalMovingAverageReversion])


if __name__ == "__main__":
    unittest.main()
