from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

import strategies.adaptive_fvg_ma_resistance as package
from strategies.adaptive_fvg_ma_resistance.strategy import AdaptiveFvgMaResistance
from strategies.adaptive_fvg_ma_resistance.strategy import AdaptiveFvgMaResistanceConfig
from strategies.adaptive_fvg_ma_resistance.strategy import signal_levels
from strategies.adaptive_fvg_ma_resistance.strategy import update_fvg

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class FvgStateTest(unittest.TestCase):
    def test_bullish_fvg_replaces_persistent_bounds(self) -> None:
        bounds = update_fvg(
            80.0,
            90.0,
            current_low=105.0,
            current_high=110.0,
            previous_close=106.0,
            high_two_bars_ago=100.0,
            low_two_bars_ago=95.0,
        )
        self.assertEqual(bounds, (95.0, 110.0))

    def test_bearish_fvg_replaces_persistent_bounds(self) -> None:
        bounds = update_fvg(
            100.0,
            110.0,
            current_low=85.0,
            current_high=90.0,
            previous_close=89.0,
            high_two_bars_ago=105.0,
            low_two_bars_ago=95.0,
        )
        self.assertEqual(bounds, (85.0, 105.0))

    def test_no_gap_keeps_previous_bounds(self) -> None:
        bounds = update_fvg(
            95.0,
            105.0,
            current_low=98.0,
            current_high=104.0,
            previous_close=101.0,
            high_two_bars_ago=103.0,
            low_two_bars_ago=97.0,
        )
        self.assertEqual(bounds, (95.0, 105.0))


class SignalLevelsTest(unittest.TestCase):
    def test_long_signal_preserves_stop_and_resistance_target(self) -> None:
        result = signal_levels(
            current_open=105.0,
            current_close=110.0,
            previous_open=106.0,
            previous_close=104.0,
            moving_average=108.0,
            fvg_low=95.0,
            fvg_high=109.0,
            resistance=120.0,
            stop_loss_percent=2.0,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.direction, "LONG")
        self.assertAlmostEqual(result.stop_price, 107.8)
        self.assertEqual(result.take_profit_price, 120.0)

    def test_short_signal_keeps_highest_high_as_original_target(self) -> None:
        result = signal_levels(
            current_open=95.0,
            current_close=90.0,
            previous_open=94.0,
            previous_close=96.0,
            moving_average=92.0,
            fvg_low=91.0,
            fvg_high=105.0,
            resistance=120.0,
            stop_loss_percent=2.0,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.direction, "SHORT")
        self.assertAlmostEqual(result.stop_price, 91.8)
        self.assertEqual(result.take_profit_price, 120.0)

    def test_rejects_reversal_against_ma_trend(self) -> None:
        result = signal_levels(
            current_open=105.0,
            current_close=110.0,
            previous_open=106.0,
            previous_close=104.0,
            moving_average=111.0,
            fvg_low=95.0,
            fvg_high=109.0,
            resistance=120.0,
            stop_loss_percent=2.0,
        )
        self.assertIsNone(result)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_numeric_defaults(self) -> None:
        config = AdaptiveFvgMaResistanceConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            initial_capital=100_000,
            leverage=10.0,
            order_fraction=0.1,
        )
        self.assertEqual(config.stop_loss_percent, 2.0)
        self.assertEqual(config.lookback_period, 50)
        self.assertEqual(config.fvg_timeframe_minutes, 60)
        self.assertEqual(config.ma_period, 20)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.leverage, 10.0)
        self.assertEqual(config.max_hold_bars, 30)
        self.assertFalse(hasattr(config, "quantity"))

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveFvgMaResistanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveFvgMaResistance(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._qty(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)

    def test_rounding_failure_preserves_order_quantity_invalid_event(self) -> None:
        config = AdaptiveFvgMaResistanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveFvgMaResistance(config)

        def reject_rounding(raw, round_down):
            raise ValueError("secret-looking arbitrary instrument error")

        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=reject_rounding,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))

        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret-looking", output.getvalue())

    def test_exposure_limit_emits_order_sizing_exposure_limit_exceeded(self) -> None:
        config = AdaptiveFvgMaResistanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveFvgMaResistance(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = AdaptiveFvgMaResistance(
            AdaptiveFvgMaResistanceConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                leverage=10.0,
                order_fraction=0.1,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy.pending_reversal = (object(), 98.0, 120.0)
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        cancelled: list[object] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs)
        )
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        self.assertIsNone(strategy.pending_reversal)
        self.assertEqual(strategy._hold_bars, 0)


if __name__ == "__main__":
    unittest.main()
