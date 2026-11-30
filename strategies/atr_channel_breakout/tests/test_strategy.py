import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_channel_breakout import (
    AtrChannelBreakoutStrategy,
    AtrChannelBreakoutStrategyConfig,
)


class AtrChannelBreakoutStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = AtrChannelBreakoutStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            sma_length=150,
            atr_length=30,
            upperband_offset=4.0,
            lowerband_offset=4.0,
            initial_capital=100_000,
            order_fraction=1.0,
        )
        self.assertEqual(config.sma_length, 150)
        self.assertEqual(config.atr_length, 30)
        self.assertEqual(config.upperband_offset, 4.0)
        self.assertEqual(config.lowerband_offset, 4.0)

    def test_channel_crossovers_preserve_both_entry_directions(self) -> None:
        long_signal = AtrChannelBreakoutStrategy._signals(
            previous_close=104.0,
            previous_sma=100.0,
            previous_upper_band=105.0,
            previous_lower_band=95.0,
            close=106.0,
            sma=100.0,
            upper_band=105.0,
            lower_band=95.0,
        )
        short_signal = AtrChannelBreakoutStrategy._signals(
            previous_close=96.0,
            previous_sma=100.0,
            previous_upper_band=105.0,
            previous_lower_band=95.0,
            close=94.0,
            sma=100.0,
            upper_band=105.0,
            lower_band=95.0,
        )
        self.assertTrue(long_signal["enter_long"])
        self.assertFalse(long_signal["enter_short"])
        self.assertTrue(short_signal["enter_short"])
        self.assertFalse(short_signal["enter_long"])

    def test_sma_crossovers_preserve_position_specific_exits(self) -> None:
        exit_long = AtrChannelBreakoutStrategy._signals(
            previous_close=101.0,
            previous_sma=100.0,
            previous_upper_band=105.0,
            previous_lower_band=95.0,
            close=99.0,
            sma=100.0,
            upper_band=105.0,
            lower_band=95.0,
        )
        exit_short = AtrChannelBreakoutStrategy._signals(
            previous_close=99.0,
            previous_sma=100.0,
            previous_upper_band=105.0,
            previous_lower_band=95.0,
            close=101.0,
            sma=100.0,
            upper_band=105.0,
            lower_band=95.0,
        )
        self.assertTrue(exit_long["exit_long"])
        self.assertFalse(exit_long["exit_short"])
        self.assertTrue(exit_short["exit_short"])
        self.assertFalse(exit_short["exit_long"])

    def test_crossovers_use_the_previous_dynamic_band_value(self) -> None:
        signal = AtrChannelBreakoutStrategy._signals(
            previous_close=104.0,
            previous_sma=100.0,
            previous_upper_band=103.0,
            previous_lower_band=95.0,
            close=106.0,
            sma=100.0,
            upper_band=105.0,
            lower_band=95.0,
        )
        self.assertFalse(signal["enter_long"])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = AtrChannelBreakoutStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertEqual(market["instrument_id"], str(instrument_id))
        self.assertEqual(market["bar_type"], str(bar_type))
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(config.order_fraction, 0.95)
        self.assertEqual(config.stop_loss_pct, 8.0)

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

    def test_percent_stop_and_sma_exit_skip_entry_sizing(self) -> None:
        strategy = AtrChannelBreakoutStrategy(
            AtrChannelBreakoutStrategyConfig(
                instrument_id=self.instrument_id,
                bar_type=self.bar_type,
                initial_capital=100_000,
                order_fraction=1.0,
                stop_loss_pct=5.0,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending_orders = lambda: False
        strategy._advance_indicators = lambda _bar: {
            "enter_long": False,
            "enter_short": False,
            "exit_long": False,
            "exit_short": False,
            "close": 94.0,
        }
        strategy._entry_price = 100.0
        sized: list[float] = []
        closed: list[tuple[object, dict[str, object]]] = []
        strategy._quantity = lambda price: sized.append(price)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        bar = Bar(
            bar_type=self.bar_type,
            open=Price.from_str("94.00"),
            high=Price.from_str("95.00"),
            low=Price.from_str("93.00"),
            close=Price.from_str("94.00"),
            volume=Quantity.from_str("1.000"),
            ts_event=1,
            ts_init=1,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])
        self.assertEqual(strategy._entry_price, 0.0)

        closed.clear()
        strategy._entry_price = 100.0
        strategy._advance_indicators = lambda _bar: {
            "enter_long": False,
            "enter_short": False,
            "exit_long": True,
            "exit_short": False,
            "close": 99.0,
        }
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])


if __name__ == "__main__":
    unittest.main()
