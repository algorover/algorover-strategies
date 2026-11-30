import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.atr_band_exit_strategy import (
    AtrBandExitStrategy,
    AtrBandExitStrategyConfig,
)


class AtrBandExitStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = AtrBandExitStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            atr_period=14,
            atr_multiplier=2.0,
            ma_period=50,
            initial_capital=100000,
            order_fraction=1.0,
        )
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_multiplier, 2.0)
        self.assertEqual(config.ma_period, 50)

    def test_entry_signal_preserves_upward_crossover_direction(self) -> None:
        self.assertTrue(AtrBandExitStrategy._crossed_above(99.0, 100.0, 101.0, 100.0))
        self.assertFalse(AtrBandExitStrategy._crossed_above(101.0, 100.0, 99.0, 100.0))
        self.assertFalse(AtrBandExitStrategy._crossed_above(None, None, 101.0, 100.0))

    def test_source_close_centered_bands_do_not_exit_for_positive_atr(self) -> None:
        for close in (1.0, 100.0, 50_000.0):
            self.assertFalse(AtrBandExitStrategy._band_exit_signal(close, 5.0, 2.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = AtrBandExitStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))
        self.assertEqual(config.order_fraction, 0.95)
        self.assertEqual(config.stop_loss_pct, 2.8)

    def test_percent_stop_closes_reduce_only_long(self) -> None:
        strategy = AtrBandExitStrategy(
            AtrBandExitStrategyConfig(
                instrument_id=self.instrument_id,
                bar_type=self.bar_type,
                initial_capital=100_000,
                order_fraction=1.0,
                stop_loss_pct=5.0,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending_orders = lambda: False
        strategy._advance_indicators = lambda bar: {
            "enter_long": False,
            "exit_long": False,
            "close": 94.0,
        }
        strategy._entry_price = 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        ts = 1
        bar = Bar(
            bar_type=self.bar_type,
            open=Price.from_str("94.00"),
            high=Price.from_str("94.00"),
            low=Price.from_str("94.00"),
            close=Price.from_str("94.00"),
            volume=Quantity.from_str("1"),
            ts_event=ts,
            ts_init=ts,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=1.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=1.0, **kwargs)

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=2.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertEqual(base.target_notional, 100000.0)
        self.assertEqual(leveraged.target_notional, 200000.0)


if __name__ == "__main__":
    unittest.main()
