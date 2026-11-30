import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_channel_mean_reversion import AtrChannelMeanReversion
from strategies.atr_channel_mean_reversion import AtrChannelMeanReversionConfig
from strategies.atr_channel_mean_reversion.strategy import _PineEma
from strategies.atr_channel_mean_reversion.strategy import _evaluate_bar_signal


class AtrChannelMeanReversionTests(unittest.TestCase):
    def test_fmz_execution_defaults_are_preserved(self):
        config = AtrChannelMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=1.0,
        )

        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.stop_loss_multiplier, 1.5)
        self.assertEqual(config.order_fraction, 1.0)

    def test_pine_ema_seeds_with_first_close(self):
        ema = _PineEma(period=3)

        values = [ema.update(close) for close in (10.0, 12.0, 11.0)]

        self.assertEqual(values, [10.0, 11.0, 11.0])

    def test_lower_channel_break_is_long_only_entry(self):
        flat = _evaluate_bar_signal(
            open_price=100.0,
            high=101.0,
            low=94.0,
            close=96.0,
            previous_low=97.0,
            atr=5.0,
            ema=100.0,
            stop_loss_multiplier=1.5,
            buy_price=None,
            is_long=False,
        )
        long = _evaluate_bar_signal(
            open_price=100.0,
            high=101.0,
            low=94.0,
            close=96.0,
            previous_low=97.0,
            atr=5.0,
            ema=100.0,
            stop_loss_multiplier=1.5,
            buy_price=98.0,
            is_long=True,
        )

        self.assertTrue(flat[0])
        self.assertFalse(long[0])

    def test_source_exit_precedence_and_dynamic_stop_are_preserved(self):
        mean_exit = _evaluate_bar_signal(
            open_price=100.0,
            high=102.0,
            low=97.0,
            close=98.0,
            previous_low=99.0,
            atr=5.0,
            ema=101.0,
            stop_loss_multiplier=1.5,
            buy_price=100.0,
            is_long=True,
        )
        stop_exit = _evaluate_bar_signal(
            open_price=100.0,
            high=101.0,
            low=91.0,
            close=96.0,
            previous_low=90.0,
            atr=5.0,
            ema=105.0,
            stop_loss_multiplier=1.5,
            buy_price=100.0,
            is_long=True,
        )

        self.assertEqual(mean_exit, (False, True, False))
        self.assertEqual(stop_exit, (False, True, True))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AtrChannelMeanReversionConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_period=strategy_data["atr_period"],
            stop_loss_multiplier=strategy_data["stop_loss_multiplier"],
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
        self.assertGreaterEqual(config.warmup_days, config.atr_period)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "atr_channel_mean_reversion",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, AtrChannelMeanReversionConfig)
        self.assertIs(descriptor.strategy_cls, AtrChannelMeanReversion)

    def test_leverage_scales_target_notional(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            max_equivalent_leverage=5.0,
        )
        one = capital_fraction_decision(leverage=1.0, **kwargs)
        two = capital_fraction_decision(leverage=2.0, **kwargs)
        self.assertEqual(two.target_notional, one.target_notional * 2)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            max_equivalent_leverage=1.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=100_000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=100_000.0, **kwargs)

    def test_source_exit_skips_entry_sizing(self) -> None:
        strategy = AtrChannelMeanReversion(
            AtrChannelMeanReversionConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=1.0,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._update_indicators = lambda _bar: None
        strategy.atr = SimpleNamespace(initialized=True, value=5.0)
        strategy.ema = SimpleNamespace(value=100.0)
        strategy.previous_low = 99.0
        strategy.buy_price = 100.0
        strategy._entry_signal_previous = False
        sized: list[float] = []
        closed: list[tuple[object, dict[str, object]]] = []
        strategy._quantity = lambda price: sized.append(price)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("102.00"),
            low=Price.from_str("97.00"),
            close=Price.from_str("98.00"),
            volume=Quantity.from_str("1.000"),
            ts_event=1,
            ts_init=1,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])
        self.assertIsNone(strategy.buy_price)


if __name__ == "__main__":
    unittest.main()
