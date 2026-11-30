import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bidirectional_macd_momentum_ema_trend import (
    BidirectionalMacdMomentumEmaTrend,
    BidirectionalMacdMomentumEmaTrendConfig,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BidirectionalMacdMomentumEmaTrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            ema_length=200,
            take_profit_ratio=2.0,
            stop_loss_ratio=1.0,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            operation_type="Long & Short",
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.10,
            max_total_exposure_fraction=0.10,
            max_equivalent_leverage=1.0,
            warmup_days=1,
        )
        strategy = BidirectionalMacdMomentumEmaTrend(config)
        self.assertEqual(strategy.config.operation_type, "Long & Short")

    def test_signal_direction_and_zero_side_rules(self) -> None:
        evaluate = BidirectionalMacdMomentumEmaTrend._evaluate_signal
        self.assertEqual(
            evaluate(
                close=101.0,
                trend_ema=100.0,
                macd=-1.0,
                signal=-1.2,
                previous_macd=-1.4,
                previous_signal=-1.3,
                operation_type="Long & Short",
            ),
            "long",
        )
        self.assertEqual(
            evaluate(
                close=99.0,
                trend_ema=100.0,
                macd=1.0,
                signal=1.2,
                previous_macd=1.4,
                previous_signal=1.3,
                operation_type="Long & Short",
            ),
            "short",
        )
        self.assertIsNone(
            evaluate(
                close=101.0,
                trend_ema=100.0,
                macd=1.0,
                signal=0.8,
                previous_macd=0.6,
                previous_signal=0.7,
                operation_type="Long & Short",
            )
        )

    def test_operation_type_restricts_signals(self) -> None:
        signal = BidirectionalMacdMomentumEmaTrend._evaluate_signal(
            close=99.0,
            trend_ema=100.0,
            macd=1.0,
            signal=1.2,
            previous_macd=1.4,
            previous_signal=1.3,
            operation_type="Long",
        )
        self.assertIsNone(signal)

    def test_bracket_prices_preserve_source_percentages(self) -> None:
        prices = BidirectionalMacdMomentumEmaTrend._bracket_prices(
            side=OrderSide.BUY,
            close=100.0,
            stop_loss_ratio=1.0,
            take_profit_ratio=2.0,
        )
        self.assertEqual(prices, (99.0, 102.0))
        prices = BidirectionalMacdMomentumEmaTrend._bracket_prices(
            side=OrderSide.SELL,
            close=100.0,
            stop_loss_ratio=1.0,
            take_profit_ratio=2.0,
        )
        self.assertEqual(prices, (101.0, 98.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = BidirectionalMacdMomentumEmaTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.macd_slow, config.macd_fast)
        self.assertGreaterEqual(config.warmup_days * 1440, config.ema_length)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "bidirectional_macd_momentum_ema_trend",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BidirectionalMacdMomentumEmaTrend)
        self.assertIs(descriptor.config_cls, BidirectionalMacdMomentumEmaTrendConfig)

    def _managed_strategy(self) -> BidirectionalMacdMomentumEmaTrend:
        strategy = BidirectionalMacdMomentumEmaTrend(BidirectionalMacdMomentumEmaTrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.1,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
            make_price=lambda value: value,
        )
        return strategy

    def test_managed_sizing_uses_current_equity_and_rejects_filled_or_reserved(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bidirectional_macd_momentum_ema_trend.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._quantity(10.0)
        self.assertEqual(quantity.as_double(), 0.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bidirectional_macd_momentum_ema_trend.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._quantity(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_reversal_closes_before_submitting_new_bracket(self) -> None:
        strategy = self._managed_strategy()
        short_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
            is_flat=lambda _instrument: False,
        )
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            close=SimpleNamespace(as_double=lambda: 10.0),
        )
        with (
            patch.object(strategy, "_advance", return_value="long"),
            patch.object(strategy, "_has_inflight_orders", return_value=False),
            patch.object(BidirectionalMacdMomentumEmaTrend, "portfolio", new_callable=PropertyMock, return_value=short_portfolio),
            patch.object(strategy, "cancel_all_orders"),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter_bracket") as enter,
        ):
            strategy.on_bar(bar)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_reversal, OrderSide.BUY)

        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(strategy, "_advance", return_value=None),
            patch.object(strategy, "_has_inflight_orders", return_value=False),
            patch.object(BidirectionalMacdMomentumEmaTrend, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_enter_bracket") as enter,
        ):
            strategy.on_bar(bar)
        enter.assert_called_once_with(OrderSide.BUY, 10.0)
        self.assertIsNone(strategy._pending_reversal)


if __name__ == "__main__":
    unittest.main()
