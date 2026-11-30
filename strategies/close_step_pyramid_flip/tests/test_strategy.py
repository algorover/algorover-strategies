import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_step_pyramid_flip import CloseStepPyramidFlip, CloseStepPyramidFlipConfig


class PackageTests(unittest.TestCase):
    def test_full_pyramid_exit_retries_after_rejected_reduce_only_order(self) -> None:
        config = CloseStepPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloseStepPyramidFlip(config)
        strategy.instrument = object()
        strategy._open_legs = int(config.pyramid_legs)
        bar = SimpleNamespace(bar_type=config.bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        state = {"long": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: state["long"], is_net_short=lambda _: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[(True, False), (False, True), (False, False), (False, False), (False, False)]), \
             patch.object(strategy, "_has_pending", side_effect=[True, False, True, False, False]) as pending, \
             patch.object(strategy, "close_all_positions") as close:
            strategy.on_bar(bar)
            close.assert_not_called()
            strategy.on_bar(bar)
            self.assertTrue(strategy._exit_requested)
            strategy.on_bar(bar)  # 退出单仍在途，不重复提交。
            close.assert_called_once()
            strategy.on_bar(bar)  # 拒绝回报后委托消失，真实持仓仍在。
            self.assertEqual(close.call_count, 2)
            state["long"] = False
            strategy.on_bar(bar)
        self.assertEqual(pending.call_args_list[0].args, (0,))
        self.assertEqual(strategy._open_legs, 0)
        self.assertFalse(strategy._exit_requested)

    def test_config_constructs(self) -> None:
        config = CloseStepPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseStepPyramidFlip(config)
        self.assertEqual(strategy.config.pyramid_legs, 4)

    def test_advance_numeric_path(self) -> None:
        config = CloseStepPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseStepPyramidFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(10):
            close += 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_signal, short_signal = strategy._advance(bar, trade=True)
            if index > 0:
                self.assertTrue(long_signal)
                self.assertFalse(short_signal)

    def test_open_leg_rejection_does_not_report_success(self) -> None:
        config = CloseStepPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.25,
        )
        strategy = CloseStepPyramidFlip(config)
        with patch.object(strategy, "_qty", return_value=None), patch.object(strategy, "submit_order") as submit:
            self.assertFalse(strategy._open_leg(OrderSide.BUY, 100.0))
        submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
