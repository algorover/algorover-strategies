import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity

from strategies.bidirectional_reversal_quantitative_trading_strategy import (
    BidirectionalReversalQuantitativeTradingStrategy,
    BidirectionalReversalQuantitativeTradingStrategyConfig,
)
from strategies.bidirectional_reversal_quantitative_trading_strategy.strategy import (
    combined_signal,
    reversal123_state,
    stochastic_value,
    volume_sma_state,
)


class SignalTests(unittest.TestCase):
    def test_fmz_defaults_are_explicitly_constructible(self) -> None:
        config = BidirectionalReversalQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            volume_sma_period=40,
            trade_reverse=False,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.30,
            max_total_exposure_fraction=0.30,
            max_equivalent_leverage=1.0,
        )
        strategy = BidirectionalReversalQuantitativeTradingStrategy(config)
        self.assertEqual(config.stochastic_period, 14)
        self.assertEqual(config.volume_sma_period, 40)
        self.assertIsInstance(strategy, BidirectionalReversalQuantitativeTradingStrategy)

    def test_stochastic_value_matches_window_formula(self) -> None:
        value = stochastic_value(18.0, (10.0, 15.0, 20.0), (5.0, 8.0, 9.0))
        self.assertAlmostEqual(value or 0.0, 100.0 * 13.0 / 15.0)

    def test_reversal_state_preserves_pine_direction(self) -> None:
        self.assertEqual(
            reversal123_state(
                (100.0, 101.0, 102.0),
                fast=60.0,
                slow=70.0,
                level=50.0,
                previous=0,
            ),
            1,
        )
        self.assertEqual(
            reversal123_state(
                (102.0, 101.0, 100.0),
                fast=40.0,
                slow=30.0,
                level=50.0,
                previous=0,
            ),
            -1,
        )

    def test_volume_state_and_intersection(self) -> None:
        self.assertEqual(volume_sma_state(volume=80.0, average=100.0, previous=0), 1)
        self.assertEqual(volume_sma_state(volume=120.0, average=100.0, previous=0), -1)
        self.assertEqual(combined_signal(1, 1), 1)
        self.assertEqual(combined_signal(-1, -1), -1)
        self.assertEqual(combined_signal(1, -1), 0)
        self.assertEqual(combined_signal(1, 1, trade_reverse=True), -1)


class PresetTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        config = BidirectionalReversalQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            stochastic_period=strategy_data["stochastic_period"],
            stochastic_k_smoothing=strategy_data["stochastic_k_smoothing"],
            stochastic_d_period=strategy_data["stochastic_d_period"],
            stochastic_level=strategy_data["stochastic_level"],
            volume_sma_period=strategy_data["volume_sma_period"],
            trade_reverse=strategy_data["trade_reverse"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.volume_sma_period)

    def _managed_strategy(self):
        strategy = BidirectionalReversalQuantitativeTradingStrategy(
            BidirectionalReversalQuantitativeTradingStrategyConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.3,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_current_equity_and_rejects_existing_or_reserved(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bidirectional_reversal_quantitative_trading_strategy.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._quantity(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bidirectional_reversal_quantitative_trading_strategy.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._quantity(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_reversal_closes_reduce_only_before_opening_new_side(self):
        strategy = self._managed_strategy()
        short_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
            is_flat=lambda _instrument: False,
        )
        with (
            patch.object(BidirectionalReversalQuantitativeTradingStrategy, "portfolio", new_callable=PropertyMock, return_value=short_portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._rebalance(1, 10.0)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertEqual(strategy._pending_reversal, OrderSide.BUY)

        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(BidirectionalReversalQuantitativeTradingStrategy, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._rebalance(1, 10.0)
        enter.assert_called_once_with(OrderSide.BUY, 10.0)
        self.assertIsNone(strategy._pending_reversal)


if __name__ == "__main__":
    unittest.main()
