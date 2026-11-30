import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, patch

from strategies.condor.scoring import get_sizing_for_score
from strategies.condor.strategy import Condor
from strategies.condor.strategy import CondorConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId


class CondorV3Tests(unittest.TestCase):
    """评分档位必须服从同一 current-equity 杠杆上限。"""

    def _fake(self):
        quantity = lambda raw, **_: SimpleNamespace(as_double=lambda: raw)
        return SimpleNamespace(
            config=SimpleNamespace(
                initial_capital=100000.0, leverage=5.0, order_fraction=0.5,
                max_total_exposure_fraction=0.8, max_equivalent_leverage=4.0,
                margin_pct=50.0, instrument_id='ETHUSDT-PERP.BINANCE',
            ),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                                       min_notional=None, make_qty=quantity),
        )

    def test_score_tiers_and_maximum_equivalent_leverage(self):
        from strategies.condor import strategy as module
        fake = self._fake()
        for score, expected in ((11, 250000.0), (13, 350000.0), (15, 400000.0)):
            leverage, margin = get_sizing_for_score(score)
            leverage = min(leverage, 5.0)
            with self.subTest(score=score), \
                 patch.object(module, 'sizing_snapshot', return_value=(100000.0, 0.0, 0.0)), \
                 patch.object(module, 'emit_order_sizing_approved') as approved:
                qty = Condor._position_quantity(fake, 100.0, leverage, margin)
                self.assertAlmostEqual(qty.as_double() * 100.0, expected)
                self.assertAlmostEqual(approved.call_args.kwargs['context']['target_notional'], expected)
        with patch.object(module, 'sizing_snapshot', return_value=(90000.0, 1.0, 0.0)), \
             patch.object(module, 'emit_order_sizing_rejection') as rejected:
            self.assertIsNone(Condor._position_quantity(fake, 100.0, 5.0, 80.0))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                             'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
        with patch.object(module, 'sizing_snapshot', return_value=(100000.0, 1.0, 0.0)), \
             patch.object(module, 'emit_order_sizing_rejection') as rejected:
            self.assertIsNone(Condor._position_quantity(fake, 100.0, 5.0, 80.0))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                             'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_position_and_reserved_exposure_reject_at_current_equity_cap(self):
        from strategies.condor import strategy as module
        fake = self._fake()
        for gross, reserved in ((200000.0, 0.0), (0.0, 200000.0)):
            with self.subTest(gross=gross, reserved=reserved), \
                 patch.object(module, 'sizing_snapshot', return_value=(50000.0, gross, reserved)), \
                 patch.object(module, 'emit_order_sizing_rejection') as rejected:
                self.assertIsNone(Condor._position_quantity(fake, 100.0, 2.0, 50.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_quantity_scales_with_current_equity(self):
        from strategies.condor import strategy as module
        fake = self._fake()
        for equity, expected_quantity in ((100000.0, 1000.0), (50000.0, 500.0)):
            with self.subTest(equity=equity), \
                 patch.object(module, 'sizing_snapshot', return_value=(equity, 0.0, 0.0)), \
                 patch.object(module, 'emit_order_sizing_approved'):
                quantity = Condor._position_quantity(fake, 100.0, 2.0, 50.0)
                self.assertAlmostEqual(quantity.as_double(), expected_quantity)

    def test_protective_exit_retries_after_cancel_until_flat(self):
        state = {'flat': False}
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='ETHUSDT-PERP.BINANCE'), id='test',
            cache=SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: []),
            portfolio=SimpleNamespace(is_flat=lambda _: state['flat']),
            close_all_positions=Mock(), cancel_order=Mock(), _clear_entry_state=Mock(),
            _exit_pending=True,
        )
        Condor._finish_exit(fake)
        fake.close_all_positions.assert_called_once_with('ETHUSDT-PERP.BINANCE', reduce_only=True)
        self.assertTrue(fake._exit_pending)
        state['flat'] = True
        Condor._finish_exit(fake)
        self.assertFalse(fake._exit_pending)
        fake._clear_entry_state.assert_called_once()

    def test_live_bar_protection_triggers_reduce_only_close(self):
        from nautilus_trader.model.enums import OrderSide
        from strategies.condor import strategy as module

        for reason, close, held_hours, peak in (
            ('stop_loss', 95.0, 1, 0.0),
            ('trailing_lock', 101.0, 1, 20.0),
            ('hard_timeout', 100.0, 25, 0.0),
        ):
            with self.subTest(reason=reason):
                instrument_id = 'ETHUSDT-PERP.BINANCE'
                entry_ns = 1_000_000_000
                bar = SimpleNamespace(
                    ts_event=entry_ns + held_hours * 3_600_000_000_000,
                    close=SimpleNamespace(as_double=lambda value=close: value),
                )
                fake = SimpleNamespace(
                    instrument=object(), id='test',
                    config=SimpleNamespace(
                        instrument_id=instrument_id, stop_loss_roe_pct=20.0,
                        max_hold_hours=24, trend_lookback=6, min_score=10.0,
                        min_4h_magnitude=0.8, min_1h_magnitude=0.3,
                        min_15m_velocity=0.1, macro_gate_threshold_pct=10.0,
                        strongly_tilted_pct=0.8,
                    ),
                    portfolio=SimpleNamespace(is_flat=lambda _: False),
                    cache=SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: []),
                    log=SimpleNamespace(info=Mock()),
                    _exit_pending=False, _entry_price=100.0,
                    _entry_side=OrderSide.BUY, _entry_leverage=5.0,
                    _entry_ns=entry_ns, _peak_roe_pct=peak,
                    _closes_4h=[100.0, 100.0], _closes_1h=[100.0, 100.0],
                    _closes_15m=[], _trend_lows=[], _trend_highs=[],
                    _daily_lows=[], _daily_highs=[],
                    _is_hourly_bar=lambda _: False, _is_trend_bar=lambda _: False,
                    _is_daily_bar=lambda _: False, _is_signal_bar=lambda _: True,
                    _append_bar=Mock(), cancel_order=Mock(), close_all_positions=Mock(),
                )
                fake._average_entry_price = lambda: Condor._average_entry_price(fake)
                fake._position_roe_pct = lambda price: Condor._position_roe_pct(fake, price)
                fake._finish_exit = lambda: Condor._finish_exit(fake)
                fake._close_position = lambda why: Condor._close_position(fake, why)
                fake._manage_open_position = lambda current, thesis: Condor._manage_open_position(fake, current, thesis)

                # 从真实 on_bar 计算保护条件，验证触发原因及 reduce-only 订单。
                with patch.object(module, 'build_thesis', return_value=None):
                    Condor.on_bar(fake, bar)
                fake.log.info.assert_called_once_with(f'Closing Condor position: {reason}')
                fake.close_all_positions.assert_called_once_with(instrument_id, reduce_only=True)
                self.assertTrue(fake._exit_pending)

    def test_workspace_can_lower_order_leverage(self):
        config = CondorConfig(
            instrument_id=InstrumentId.from_str('ETHUSDT-PERP.BINANCE'),
            bar_type=BarType.from_str('ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL'),
            leverage=2.0, max_leverage=5.0, max_equivalent_leverage=1.6,
        )
        self.assertEqual(Condor(config).config.leverage, 2.0)


if __name__ == '__main__':
    unittest.main()

class CondorSizingRefusalTests(unittest.TestCase):
    """同一评分档位的确定性拒绝不自动逐根重试。"""

    def test_thesis_gap_rearms_sizing(self):
        from strategies.condor import strategy as module
        bar = SimpleNamespace(ts_event=1_700_000_000_000_000_000,
                              close=SimpleNamespace(as_double=lambda: 100.0))
        thesis = {'direction': 'LONG', 'leverage': 10.0, 'margin_pct': 80.0}
        fake = SimpleNamespace(
            instrument=object(), _exit_pending=False,
            _is_hourly_bar=lambda _: False, _is_trend_bar=lambda _: False,
            _is_daily_bar=lambda _: False, _is_signal_bar=lambda _: True,
            _append_bar=Mock(), _closes_4h=[1, 2], _closes_1h=[1, 2],
            _closes_15m=[], _trend_lows=[], _trend_highs=[],
            _daily_lows=[], _daily_highs=[],
            config=SimpleNamespace(instrument_id='ETHUSDT-PERP.BINANCE',
                trend_lookback=6, min_score=10.0, min_4h_magnitude=0.8,
                min_1h_magnitude=0.3, min_15m_velocity=0.1,
                macro_gate_threshold_pct=10.0, strongly_tilted_pct=0.8,
                allow_short=False, leverage=5.0, max_leverage=5.0, margin_pct=50.0),
            portfolio=SimpleNamespace(is_flat=lambda _: True),
            cache=SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: []),
            id='test', _entry_side=None, _clear_entry_state=Mock(),
            _recently_signaled=lambda _: False, _can_enter=lambda _: True,
            _enter=Mock(return_value=False), _blocked_thesis=None,
        )
        with patch.object(module, 'build_thesis', side_effect=[thesis, thesis, None, thesis]):
            for _ in range(4):
                Condor.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)


class BatchSnapshotRecoveryTests(unittest.TestCase):
    """快照暂时故障不产生 correct_input 锁，恢复后同一输入可开仓。"""

    def test_snapshot_error_propagates_then_same_input_succeeds(self):
        targets = (
            ('condor', 'Condor', '_position_quantity', (100.0, 5.0, 50.0)),
            ('connecticut_turtle_l1_l2_pyramid_long', 'ConnecticutTurtleL1L2PyramidLong', '_qty', (100.0, 0.06)),
            ('connors_percent_b_sma200_long', 'ConnorsPercentBSma200Long', '_qty', (100.0,)),
            ('connors_rsi2_ma120_flip', 'ConnorsRsi2Ma120Flip', '_qty', (100.0,)),
            ('connors_rsi2_sma200_reversal_flip', 'ConnorsRsi2Sma200ReversalFlip', '_qty', (100.0,)),
            ('connors_rsi_dual_ma_long', 'ConnorsRsiDualMaLong', '_qty', (100.0,)),
            ('consecutive_bar_channel_reversal_flip', 'ConsecutiveBarChannelReversalFlip', '_qty', (100.0,)),
            ('consecutive_candle_color_timed_flip', 'ConsecutiveCandleColorTimedFlip', '_qty', (100.0,)),
        )
        for slug, class_name, method, args in targets:
            with self.subTest(slug=slug):
                module = import_module(f'strategies.{slug}.strategy')
                strategy = getattr(module, class_name)
                fake = SimpleNamespace(
                    config=SimpleNamespace(
                        initial_capital=100000.0, leverage=5.0 if slug == 'condor' else 1.0,
                        order_fraction=0.5 if slug == 'condor' else 0.3,
                        pyramid_leg_fraction=0.06, margin_pct=50.0,
                        max_total_exposure_fraction=0.8 if slug == 'condor' else 0.6,
                        max_equivalent_leverage=4.0 if slug == 'condor' else 1.0,
                        instrument_id='BTCUSDT-PERP.BINANCE',
                    ),
                    instrument=SimpleNamespace(
                        multiplier=1.0, min_quantity=None, min_notional=None,
                        make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw),
                    ),
                )
                with patch.object(module, 'sizing_snapshot', side_effect=RuntimeError('snapshot unavailable')), \
                     patch.object(module, 'emit_order_sizing_rejection') as rejected:
                    with self.assertRaisesRegex(RuntimeError, 'snapshot unavailable'):
                        getattr(strategy, method)(fake, *args)
                    rejected.assert_not_called()
                with patch.object(module, 'sizing_snapshot', return_value=(100000.0, 0.0, 0.0)):
                    self.assertIsNotNone(getattr(strategy, method)(fake, *args))
