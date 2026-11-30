import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.combo_ema_three_bar_reversal import ComboEmaThreeBarReversal
from strategies.combo_ema_three_bar_reversal import ComboEmaThreeBarReversalConfig
from strategies.combo_ema_three_bar_reversal.strategy import _combined_signal
from strategies.combo_ema_three_bar_reversal.strategy import _ema_envelope_position
from strategies.combo_ema_three_bar_reversal.strategy import _three_bar_position


class ComboEmaThreeBarReversalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = ComboEmaThreeBarReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            length=14,
            reverse=False,
            initial_capital=100000,
            order_fraction=0.00071364,
        )
        strategy = ComboEmaThreeBarReversal(config)

        self.assertEqual(strategy.config.length, 14)
        self.assertFalse(strategy.config.reverse)

    def test_ema_envelope_rule_preserves_direction_and_state(self) -> None:
        self.assertEqual(_ema_envelope_position(8.0, 12, 10, 11, 9, 8, 0), -1)
        self.assertEqual(_ema_envelope_position(12.0, 11, 8, 10, 9, 11, 0), 1)
        self.assertEqual(_ema_envelope_position(10.0, 11, 9, 11, 9, 11, -1), -1)

    def test_three_bar_pattern_directions_and_persistence(self) -> None:
        bullish = _three_bar_position(
            (10, 11, 8, 9),
            (9, 10, 7, 8),
            (9, 11, 8, 10),
            0,
        )
        bearish = _three_bar_position(
            (9, 11, 8, 10),
            (10, 12, 9, 11),
            (10, 11, 8, 9),
            0,
        )
        unchanged = _three_bar_position(
            (10, 11, 9, 10),
            (10, 11, 9, 10),
            (10, 11, 9, 10),
            bullish,
        )

        self.assertEqual(bullish, 1)
        self.assertEqual(bearish, -1)
        self.assertEqual(unchanged, 1)

    def test_combination_uses_prior_pattern_state_and_reverse_flag(self) -> None:
        self.assertEqual(_combined_signal(1, 1, False), 1)
        self.assertEqual(_combined_signal(-1, -1, False), -1)
        self.assertEqual(_combined_signal(1, -1, False), 0)
        self.assertEqual(_combined_signal(1, 1, True), -1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = ComboEmaThreeBarReversalConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            length=values["length"],
            reverse=values["reverse"],
            warmup_days=values["warmup_days"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
        )

        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days, config.length)
        self.assertFalse(preset["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.combo_ema_three_bar_reversal as package

        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, StrategyConfig)
        ]
        strategy_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, Strategy)
        ]

        self.assertEqual(config_types, [ComboEmaThreeBarReversalConfig])
        self.assertEqual(strategy_types, [ComboEmaThreeBarReversal])


class ManagedBehaviorTest(unittest.TestCase):
    def _strategy(self):
        return ComboEmaThreeBarReversal(ComboEmaThreeBarReversalConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.00071364,
        ))

    def test_first_order_and_second_order_cap(self):
        strategy=self._strategy()
        strategy.instrument=SimpleNamespace(
            multiplier=1.0, min_quantity=Quantity.from_str("0.01"), min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.2f}"),
        )
        with patch("strategies.combo_ema_three_bar_reversal.strategy.sizing_snapshot",return_value=(100000,0,0)):
            self.assertEqual(strategy._qty(71.364).as_double(),1.0)
        for gross,reserved in ((99950,0),(0,99950)):
            with patch("strategies.combo_ema_three_bar_reversal.strategy.sizing_snapshot",return_value=(100000,gross,reserved)), \
                 patch("strategies.combo_ema_three_bar_reversal.strategy.emit_order_sizing_rejection") as rejected:
                self.assertIsNone(strategy._qty(71.364))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value,'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_async_reversal_cancel_close_and_flat_entry(self):
        strategy=self._strategy(); strategy.instrument=object()
        stale=SimpleNamespace(is_reduce_only=False,is_pending_cancel=False,side=OrderSide.SELL)
        state={'short':True,'orders':[stale]}
        cache=SimpleNamespace(orders_open=lambda **_:state['orders'],orders_inflight=lambda **_:[])
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:state['short'])
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'cancel_order') as cancel, \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_enter',return_value=True) as enter:
            strategy._apply_signal(1,71.364)
            cancel.assert_called_once_with(stale); close.assert_not_called(); enter.assert_not_called()
            stale.is_pending_cancel=True
            strategy._apply_signal(1,71.364)
            cancel.assert_called_once()
            state['orders']=[]
            strategy._apply_signal(1,71.364)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            strategy._apply_signal(1,71.364)
            self.assertEqual(close.call_count,2)
            enter.assert_not_called()
            state['short']=False
            strategy._apply_signal(1,71.364)
            enter.assert_called_once_with(OrderSide.BUY,71.364)

    def test_flat_signal_exit_and_sizing_rejection_wait_for_signal_change(self):
        strategy=self._strategy(); strategy.instrument=object()
        cache=SimpleNamespace(orders_open=lambda **_:[],orders_inflight=lambda **_:[])
        state={'long':True}
        portfolio=SimpleNamespace(is_net_long=lambda _:state['long'],is_net_short=lambda _:False)
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_enter',return_value=False) as enter:
            strategy._apply_signal(0,71.364)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            state['long']=False
            strategy._apply_signal(1,71.364)
            self.assertEqual(strategy._rejected_signal,1)
            strategy._apply_signal(1,71.364)
            enter.assert_called_once()

    def test_snapshot_fault_does_not_lock_persistent_signal(self):
        strategy=self._strategy()
        strategy.instrument=SimpleNamespace(
            multiplier=1.0,min_quantity=Quantity.from_str('0.01'),min_notional=None,
            make_qty=lambda raw,round_down:Quantity.from_str(f'{raw:.2f}'),
        )
        cache=SimpleNamespace(orders_open=lambda **_:[],orders_inflight=lambda **_:[])
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:False)
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(type(strategy),'order_factory',new_callable=PropertyMock) as factory, \
             patch.object(strategy,'submit_order') as submit, \
             patch('strategies.combo_ema_three_bar_reversal.strategy.sizing_snapshot',side_effect=[RuntimeError('snapshot unavailable'),(100000,0,0)]) as snapshot:
            factory.return_value.market.return_value=object()
            strategy._apply_signal(1,71.364)
            self.assertIsNone(strategy._rejected_signal)
            submit.assert_not_called()
            strategy._apply_signal(1,71.364)
            submit.assert_called_once()
            self.assertEqual(snapshot.call_count,2)


if __name__ == "__main__":
    unittest.main()
