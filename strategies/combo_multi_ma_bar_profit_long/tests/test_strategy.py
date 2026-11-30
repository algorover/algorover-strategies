import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_multi_ma_bar_profit_long import (
    ComboMultiMaBarProfitLong,
    ComboMultiMaBarProfitLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int, *, open_: float | None = None) -> Bar:
    ts = (index + 1) * 3_600_000_000_000
    o = open_ if open_ is not None else close - 1.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{max(o, close) + 2:.2f}"),
        low=Price.from_str(f"{min(o, close) - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ComboMultiMaBarProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.max_bars, 10)

    def test_advance_smoke(self) -> None:
        strategy = ComboMultiMaBarProfitLong(
            ComboMultiMaBarProfitLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(30):
            strategy._advance(bar=_bar(100.0 - i * 0.1, i), trade=False, is_long=False)


if __name__ == "__main__":
    unittest.main()


class V3ContractTests(unittest.TestCase):
    """覆盖多均线长仓的退出重试与受管开仓敞口。"""

    def test_pending_exit_survives_rejection_until_true_flat(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.combo_multi_ma_bar_profit_long.strategy import ComboMultiMaBarProfitLong
        state = {"long": True}
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=object(), signal_bar_type=BAR_TYPE, _exit_requested=False,
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: False),
            _advance=Mock(return_value=(False, True)), _pending_orders=lambda: [],
            close_all_positions=Mock(), _reset_cycle=Mock(), _enter=Mock(),
        )
        bar = _bar(100.0, 2)
        ComboMultiMaBarProfitLong.on_bar(fake, bar)
        ComboMultiMaBarProfitLong.on_bar(fake, bar)
        self.assertTrue(fake._exit_requested)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake._enter.assert_not_called()
        state["long"] = False
        fake._advance.return_value = (False, False)
        ComboMultiMaBarProfitLong.on_bar(fake, bar)
        self.assertFalse(fake._exit_requested)
        fake._reset_cycle.assert_called_once()

    def test_existing_exposure_rejects_opening(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from strategies.combo_multi_ma_bar_profit_long import strategy as module
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3, max_total_exposure_fraction=0.3,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                       make_qty=Mock()),
        )
        for equity, gross in ((100000.0, 100000.0), (50000.0, 50000.0)):
            with self.subTest(equity=equity, gross=gross), \
                 patch.object(module, "sizing_snapshot", return_value=(equity, gross, 0.0)), \
                 patch.object(module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(module.ComboMultiMaBarProfitLong._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_exit_cancels_opening_but_keeps_reduce_only_order(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_multi_ma_bar_profit_long.strategy import ComboMultiMaBarProfitLong
        opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_open=False, is_inflight=True,
                                  is_active_local=False, is_pending_cancel=False)
        exit_order = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True,
                                     is_open=True, is_inflight=False,
                                     is_active_local=False, is_pending_cancel=False)
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=object(), signal_bar_type=BAR_TYPE, _exit_requested=False,
            portfolio=SimpleNamespace(is_net_long=lambda _: True,
                                      is_net_short=lambda _: False),
            _advance=Mock(return_value=(False, True)),
            _pending_orders=lambda: [opening, exit_order],
            close_all_positions=Mock(), cancel_order=Mock(), _enter=Mock(),
        )
        ComboMultiMaBarProfitLong.on_bar(fake, _bar(100.0, 3))
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()

    def test_live_max_holding_bars_triggers_reduce_only_exit(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.combo_multi_ma_bar_profit_long.strategy import ComboMultiMaBarProfitLong
        average = lambda value: SimpleNamespace(initialized=True, value=value,
                                                update_raw=Mock())
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE",
                                   max_bars=2, max_profit_closes=5),
            instrument=object(), signal_bar_type=BAR_TYPE, _exit_requested=False,
            portfolio=SimpleNamespace(is_net_long=lambda _: True,
                                      is_net_short=lambda _: False),
            _sma01=average(90.0), _sma02=average(90.0), _sma03=average(90.0),
            _ema01=average(90.0), _ema02=average(90.0),
            _entry_price=100.0, _bars_since_entry=2, _max_profit_count=0,
            _stash_prev=Mock(), _pending_orders=lambda: [],
            close_all_positions=Mock(), _enter=Mock(),
        )
        fake._advance = lambda **kwargs: ComboMultiMaBarProfitLong._advance(fake, **kwargs)
        ComboMultiMaBarProfitLong.on_bar(fake, _bar(90.0, 4))
        self.assertTrue(fake._exit_requested)
        fake.close_all_positions.assert_called_once_with(
            "BTCUSDT-PERP.BINANCE", reduce_only=True,
        )
        fake._enter.assert_not_called()
