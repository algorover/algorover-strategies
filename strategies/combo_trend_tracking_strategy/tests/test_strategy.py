from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from strategies import combo_trend_tracking_strategy as strategy_package
from strategies.combo_trend_tracking_strategy.strategy import ComboTrendTrackingStrategyConfig
from strategies.combo_trend_tracking_strategy.strategy import ComboTrendTrackingStrategy
from strategies.combo_trend_tracking_strategy.strategy import combo_position_signal
from strategies.combo_trend_tracking_strategy.strategy import fmz_action


class SignalRulesTest(unittest.TestCase):
    def test_indicator_states_must_agree(self) -> None:
        self.assertEqual(combo_position_signal(1, 1), 1)
        self.assertEqual(combo_position_signal(-1, -1), -1)
        self.assertEqual(combo_position_signal(1, -1), 0)
        self.assertEqual(combo_position_signal(1, 0), 0)

    def test_trade_reverse_inverts_only_directional_signals(self) -> None:
        self.assertEqual(combo_position_signal(1, 1, reverse=True), -1)
        self.assertEqual(combo_position_signal(-1, -1, reverse=True), 1)
        self.assertEqual(combo_position_signal(1, -1, reverse=True), 0)

    def test_position_lifecycle_matches_strategy_entry_and_close_all(self) -> None:
        self.assertEqual(fmz_action(1, "FLAT"), "ENTER_LONG")
        self.assertEqual(fmz_action(-1, "FLAT"), "ENTER_SHORT")
        self.assertEqual(fmz_action(1, "SHORT"), "REVERSE_LONG")
        self.assertEqual(fmz_action(-1, "LONG"), "REVERSE_SHORT")
        self.assertEqual(fmz_action(0, "LONG"), "EXIT")
        self.assertEqual(fmz_action(0, "SHORT"), "EXIT")
        self.assertIsNone(fmz_action(1, "LONG"))
        self.assertIsNone(fmz_action(0, "FLAT"))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = ComboTrendTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            dti_r=14,
            dti_s=10,
            dti_u=5,
            oversold=45.0,
            overbought=-45.0,
            reverse=False,
            initial_capital=5000,
            order_fraction=0.0125762,
            warmup_days=2,
        )
        self.assertEqual(
            (
                config.length,
                config.k_smoothing,
                config.d_length,
                config.level,
                config.dti_r,
                config.dti_s,
                config.dti_u,
                config.oversold,
                config.overbought,
                config.reverse,
            ),
            (14, 1, 3, 50.0, 14, 10, 5, 45.0, -45.0, False),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = ComboTrendTrackingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.overbought, 0.0)
        self.assertGreater(config.oversold, config.overbought)
        warmup_bars = max(
            config.length + config.k_smoothing + config.d_length - 2,
            config.dti_r + config.dti_s + config.dti_u - 2,
        )
        self.assertGreaterEqual(config.warmup_days * 96, warmup_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("combo_trend_tracking_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "ComboTrendTrackingStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "ComboTrendTrackingStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["ComboTrendTrackingStrategy", "ComboTrendTrackingStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "combo-trend-tracking-strategy")


class ManagedBehaviorTest(unittest.TestCase):
    def _strategy(self):
        return ComboTrendTrackingStrategy(ComboTrendTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=5000, order_fraction=0.0125762,
        ))

    def test_first_order_and_existing_or_reserved_second_order_cap(self):
        strategy=self._strategy()
        strategy.instrument=SimpleNamespace(
            multiplier=1.0,min_quantity=Quantity.from_str('0.01'),min_notional=None,
            make_qty=lambda raw,round_down:Quantity.from_str(f'{raw:.2f}'),
        )
        with patch('strategies.combo_trend_tracking_strategy.strategy.sizing_snapshot',return_value=(5000,0,0)):
            self.assertEqual(strategy._qty(62.881).as_double(),1.0)
        for gross,reserved in ((4950,0),(0,4950)):
            with patch('strategies.combo_trend_tracking_strategy.strategy.sizing_snapshot',return_value=(5000,gross,reserved)), \
                 patch('strategies.combo_trend_tracking_strategy.strategy.emit_order_sizing_rejection') as rejected:
                self.assertIsNone(strategy._qty(62.881))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value,'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_async_reversal_cancels_opening_then_closes_until_real_flat(self):
        strategy=self._strategy();strategy.instrument=object()
        stale=SimpleNamespace(is_reduce_only=False,is_pending_cancel=False,side=OrderSide.SELL)
        state={'short':True,'orders':[stale]}
        cache=SimpleNamespace(orders_open=lambda **_:state['orders'],orders_inflight=lambda **_:[])
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:state['short'])
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'cancel_order') as cancel, \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_submit_entry',return_value=True) as enter:
            strategy._rebalance(1,62.881)
            cancel.assert_called_once_with(stale);close.assert_not_called();enter.assert_not_called()
            stale.is_pending_cancel=True
            strategy._rebalance(1,62.881)
            cancel.assert_called_once()
            state['orders']=[]
            strategy._rebalance(1,62.881)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            strategy._rebalance(1,62.881)
            self.assertEqual(close.call_count,2)
            enter.assert_not_called()
            state['short']=False
            strategy._rebalance(1,62.881)
            enter.assert_called_once_with(OrderSide.BUY,62.881)

    def test_zero_signal_exit_and_deterministic_rejection_suppression(self):
        strategy=self._strategy();strategy.instrument=object()
        cache=SimpleNamespace(orders_open=lambda **_:[],orders_inflight=lambda **_:[])
        state={'long':True}
        portfolio=SimpleNamespace(is_net_long=lambda _:state['long'],is_net_short=lambda _:False)
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_submit_entry',return_value=False) as enter:
            strategy._rebalance(0,62.881)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            state['long']=False
            strategy._rebalance(1,62.881)
            self.assertEqual(strategy._rejected_signal,1)
            strategy._rebalance(1,62.881)
            enter.assert_called_once()

    def test_snapshot_fault_recovers_on_next_same_signal(self):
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
             patch('strategies.combo_trend_tracking_strategy.strategy.sizing_snapshot',side_effect=[RuntimeError('snapshot unavailable'),(5000,0,0)]) as snapshot:
            factory.return_value.market.return_value=object()
            strategy._rebalance(1,62.881)
            self.assertIsNone(strategy._rejected_signal)
            submit.assert_not_called()
            strategy._rebalance(1,62.881)
            submit.assert_called_once()
            self.assertEqual(snapshot.call_count,2)


if __name__ == "__main__":
    unittest.main()
