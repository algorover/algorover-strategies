import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.composite_ma_reaction_flip import CompositeMaReactionFlip, CompositeMaReactionFlipConfig


def _bar(close: float, ts: int, *, spread: float = 2.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CompositeMaReactionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CompositeMaReactionFlip(config)
        self.assertEqual(strategy.config.reaction_pct, 0.5)

    def test_advance_synthetic_bars(self) -> None:
        config = CompositeMaReactionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CompositeMaReactionFlip(config)
        for i in range(40):
            strategy._advance(_bar(100.0 + i, i), trade=False)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_ma_reaction_flip.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3,
                                   max_total_exposure_fraction=0.3,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                                       min_notional=None, make_qty=Mock()),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, "sizing_snapshot", return_value=(equity, gross, reserved)), \
                 patch.object(module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(cls._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_snapshot_failure_keeps_original_exception(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from strategies.composite_ma_reaction_flip import strategy as module
        fake = SimpleNamespace(instrument=object())
        with patch.object(module, "sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")), \
             patch.object(module, "emit_order_sizing_rejection") as rejected:
            with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
                CompositeMaReactionFlip._qty(fake, 100.0)
            rejected.assert_not_called()


class V3EventTargetTests(unittest.TestCase):
    """反手平仓单在途时保留最新 reaction 目标。"""

    def test_met_target_waits_with_reduce_only_pending(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        from strategies.composite_ma_reaction_flip.strategy import CompositeMaReactionFlip
        exit_order = SimpleNamespace(is_reduce_only=True)
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: True,
                                      is_net_short=lambda _: False),
            _pending_orders=lambda: [exit_order], _pending_target=1,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        CompositeMaReactionFlip._rebalance(fake, 1, 100.0)
        self.assertEqual(fake._pending_target, 1)
        fake._enter.assert_not_called()


class V3AsyncReactionTests(unittest.TestCase):
    """旧反手平仓在途时，新反应信号必须保存到真实空仓。"""

    def test_new_reaction_survives_old_reduce_only_close(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.composite_ma_reaction_flip.strategy import CompositeMaReactionFlip
        state = {"long": True, "short": False}
        pending = []
        signals = iter(((False, True), (True, False), (False, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type,
                              close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: pending[:], _pending_target=0,
            _sizing_blocked_direction=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        fake._rebalance = lambda desired, close: CompositeMaReactionFlip._rebalance(fake, desired, close)
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, -1)
        fake.close_all_positions.assert_called_once()
        pending.append(SimpleNamespace(is_reduce_only=True))
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 1)
        fake._enter.assert_not_called()
        pending.clear()
        state["long"] = False
        CompositeMaReactionFlip.on_bar(fake, bar)
        fake._enter.assert_called_once()

    def test_snapshot_failure_can_resume_saved_reaction(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        signals = iter(((True, False), (False, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_direction=0,
            cancel_order=Mock(), close_all_positions=Mock(),
            _enter=Mock(side_effect=[RuntimeError("snapshot unavailable"), True]),
        )
        fake._rebalance = lambda desired, close: CompositeMaReactionFlip._rebalance(fake, desired, close)
        with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
            CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual((fake._pending_target, fake._sizing_blocked_direction), (1, 0))
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

    def test_sizing_rejection_needs_new_reaction(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        state = {"long": False, "short": False}
        signals = iter(((True, False), (True, False), (False, False), (True, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_direction=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(side_effect=[False, True]),
        )
        fake._rebalance = lambda desired, close: CompositeMaReactionFlip._rebalance(fake, desired, close)
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 0)
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        CompositeMaReactionFlip.on_bar(fake, bar)
        CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

    def test_opposite_reaction_unlocks_rejected_direction(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        signals = iter(((True, False), (False, True), (True, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_direction=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(side_effect=[False, True, True]),
        )
        fake._rebalance = lambda desired, close: CompositeMaReactionFlip._rebalance(fake, desired, close)
        for _ in range(3):
            CompositeMaReactionFlip.on_bar(fake, bar)
        self.assertEqual([call.args[0] for call in fake._enter.call_args_list],
                         [OrderSide.BUY, OrderSide.SELL, OrderSide.BUY])
