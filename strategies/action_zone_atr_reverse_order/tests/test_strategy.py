import json
import unittest
from pathlib import Path

from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.action_zone_atr_reverse_order import (
    ActionZoneAtrReverseOrder,
    ActionZoneAtrReverseOrderConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.00:.2f}"),
        low=Price.from_str(f"{close - 1.00:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=(index + 1) * 3_600_000_000_000,
        ts_init=(index + 1) * 3_600_000_000_000,
    )


class ActionZoneAtrReverseOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = ActionZoneAtrReverseOrderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=1.0,
            fast_ma_period=12,
            slow_ma_period=26,
            atr_period=14,
            atr_inner_multiplier=1.0,
            atr_mid_multiplier=2.0,
            atr_outer_multiplier=3.0,
            min_hold_bars=8,
        )
        self.assertEqual(config.fast_ma_period, 12)
        self.assertEqual(config.slow_ma_period, 26)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_mid_multiplier, 2.0)
        self.assertEqual(config.min_hold_bars, 8)

    def test_signal_direction_follows_ema_regime_cross(self) -> None:
        config = ActionZoneAtrReverseOrderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=1.0,
            fast_ma_period=2,
            slow_ma_period=3,
            atr_period=2,
        )
        strategy = ActionZoneAtrReverseOrder(config)
        signals = []
        closes = [10.0, 9.0, 8.0, 9.0, 11.0, 12.0, 10.0, 8.0]
        for index, close in enumerate(closes):
            result = strategy._advance_indicators(_bar(self.bar_type, close, index))
            if result is not None:
                signals.append((bool(result["go_long"]), bool(result["go_short"])))
        self.assertIn((True, False), signals)
        self.assertIn((False, True), signals)

    def test_stop_ratchets_only_toward_the_position(self) -> None:
        config = ActionZoneAtrReverseOrderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=1.0,
            fast_ma_period=2,
            slow_ma_period=3,
            atr_period=2,
        )
        strategy = ActionZoneAtrReverseOrder(config)
        strategy._long_stop = 95.0
        strategy._short_stop = 105.0
        strategy._hold_length = 0
        signal = {
            "go_long": False,
            "go_short": False,
            "over_band": False,
            "under_band": False,
            "fast_ema": 100.0,
            "atr": 1.0,
            "previous_high": 101.0,
            "previous_low": 99.0,
        }
        bar = _bar(self.bar_type, 100.0, 0)
        strategy._manage_long(bar, signal)
        strategy._manage_short(bar, signal)
        self.assertEqual(strategy._long_stop, 98.0)
        self.assertEqual(strategy._short_stop, 102.0)

    def test_long_atr_stop_hit_closes_reduce_only_position(self) -> None:
        config = ActionZoneAtrReverseOrderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=1.0,
            fast_ma_period=2,
            slow_ma_period=3,
            atr_period=2,
        )
        strategy = ActionZoneAtrReverseOrder(config)
        strategy._hold_length = 0
        strategy._long_stop = 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        signal = {
            "go_long": False,
            "go_short": False,
            "over_band": False,
            "under_band": False,
            "fast_ema": 100.0,
            "atr": 0.1,
            "previous_high": 101.0,
            "previous_low": 99.0,
        }
        strategy._manage_long(_bar(self.bar_type, 100.0, 0), signal)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = ActionZoneAtrReverseOrder(
            ActionZoneAtrReverseOrderConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                initial_capital=100_000,
                order_fraction=1.0,
                fast_ma_period=2,
                slow_ma_period=3,
                atr_period=2,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending_orders = lambda: False
        strategy._advance_indicators = lambda bar: {
            "go_long": False,
            "go_short": False,
            "over_band": False,
            "under_band": False,
            "fast_ema": 100.0,
            "atr": 1.0,
            "previous_high": 101.0,
            "previous_low": 99.0,
        }
        strategy._hold_length = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(self.bar_type, 100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_length, 0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = ActionZoneAtrReverseOrderConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))


if __name__ == "__main__":
    unittest.main()
