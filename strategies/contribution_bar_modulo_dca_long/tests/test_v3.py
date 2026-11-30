import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from strategies.contribution_bar_modulo_dca_long import strategy as module


class V3SizingTests(unittest.TestCase):
    """当前权益、持仓和待成交开仓单共同约束下一笔订单。"""

    def _fake(self):
        return SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000.0, leverage=1.0,
                order_fraction=.1, max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0, instrument_id='BTCUSDT-PERP.BINANCE'),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                min_notional=None, make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw)),
            order_factory=SimpleNamespace(market=Mock()), submit_order=Mock(),
        )

    def test_existing_exposure_and_equity_loss_reject_next_order(self):
        fake = self._fake()
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, 'sizing_snapshot', return_value=(equity, gross, reserved)), \
                 patch.object(module, 'emit_order_sizing_rejection') as rejected:
                module.ContributionBarModuloDcaLong._submit_contribution(fake, 100.0)
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
                fake.submit_order.assert_not_called()

    def test_runtime_snapshot_error_stays_runtime_error(self):
        fake = self._fake()
        with patch.object(module, 'sizing_snapshot', side_effect=RuntimeError('snapshot unavailable')), \
             patch.object(module, 'emit_order_sizing_rejection') as rejected:
            with self.assertRaisesRegex(RuntimeError, 'snapshot unavailable'):
                module.ContributionBarModuloDcaLong._submit_contribution(fake, 100.0)
            rejected.assert_not_called()
            fake.submit_order.assert_not_called()


class V3ContinuousBarTests(unittest.TestCase):
    """定投日只尝试一次；非定投日不能补发上次被拒的订单。"""

    def test_due_bar_is_not_replayed_after_rejection(self):
        cls = module.ContributionBarModuloDcaLong
        bar_type = object()
        price = SimpleNamespace(as_double=lambda: 100.0)
        bar = SimpleNamespace(bar_type=bar_type, close=price)
        due = iter((True, False, False))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            _advance=lambda *_args, **_kwargs: next(due), _has_pending=lambda: False,
            _submit_contribution=Mock(),
        )
        for _ in range(3):
            cls.on_bar(fake, bar)
        fake._submit_contribution.assert_called_once_with(100.0)


class V3ApprovedSizingTests(unittest.TestCase):
    """杠杆只线性放大目标名义额，合约乘数进入数量换算。"""

    def test_linear_leverage_and_contract_multiplier(self):
        fake = V3SizingTests()._fake()
        fake.instrument.multiplier = 2.0
        fake.config.max_total_exposure_fraction = 1.0
        fake.config.max_equivalent_leverage = 3.0
        observed = []
        with patch.object(module, 'sizing_snapshot', return_value=(200000.0, 0.0, 0.0)), \
             patch.object(module, 'emit_order_sizing_approved') as approved:
            for leverage in (1.0, 2.0):
                fake.config.leverage = leverage
                module.ContributionBarModuloDcaLong._submit_contribution(fake, 100.0)
                observed.append(fake.order_factory.market.call_args.kwargs["quantity"].as_double())
            self.assertEqual(observed, [100.0, 200.0])
            self.assertEqual(approved.call_count, 2)
