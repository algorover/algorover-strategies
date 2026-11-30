import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dema_rsi import DemaRsiStrategy
from strategies.dema_rsi import DemaRsiStrategyConfig
from strategies.dema_rsi.strategy import _Ema
from strategies.dema_rsi.strategy import _WilderRsi


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DemaRsiStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_length=21,
            rsi_length=4,
            rsi_smooth=4,
            max_order_per_day=6,
            order_fraction=0.1,
            take_profit_ticks=100000,
            stop_loss_ticks=100000,
            trail_ticks=150,
            use_session=True,
            session_start_minute=240,
            session_end_minute=900,
        )
        strategy = DemaRsiStrategy(config)
        self.assertEqual(strategy.config.ma_length, 21)
        self.assertEqual(strategy.config.rsi_length, 4)
        self.assertEqual(strategy.config.rsi_smooth, 4)
        self.assertEqual(strategy.config.trail_ticks, 150)

    def test_pine_ema_and_wilder_rsi_seeding(self) -> None:
        ema = _Ema(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)
        rsi = _WilderRsi(2)
        self.assertIsNone(rsi.update(10.0))
        self.assertIsNone(rsi.update(12.0))
        self.assertAlmostEqual(rsi.update(11.0), 100.0 * 1.0 / 1.5)

    def test_crossovers_use_inclusive_previous_and_strict_current_values(self) -> None:
        self.assertEqual(DemaRsiStrategy.crossed(50.0, 50.0, 51.0, 50.0), (True, False))
        self.assertEqual(DemaRsiStrategy.crossed(50.0, 50.0, 49.0, 50.0), (False, True))
        self.assertEqual(DemaRsiStrategy.crossed(49.0, 50.0, 50.0, 50.0), (False, False))
        self.assertEqual(DemaRsiStrategy.crossed(None, None, 51.0, 50.0), (False, False))

    def test_session_is_utc_start_inclusive_and_end_exclusive(self) -> None:
        def timestamp(hour: int) -> int:
            value = datetime(2026, 8, 20, hour, tzinfo=timezone.utc)
            return int(value.timestamp() * 1_000_000_000)

        contains = DemaRsiStrategy.session_contains
        self.assertFalse(contains(timestamp_ns=timestamp(3), start_minute=240, end_minute=900, enabled=True))
        self.assertTrue(contains(timestamp_ns=timestamp(4), start_minute=240, end_minute=900, enabled=True))
        self.assertTrue(contains(timestamp_ns=timestamp(14), start_minute=240, end_minute=900, enabled=True))
        self.assertFalse(contains(timestamp_ns=timestamp(15), start_minute=240, end_minute=900, enabled=True))
        self.assertTrue(contains(timestamp_ns=timestamp(23), start_minute=240, end_minute=900, enabled=False))

    def test_bar_path_matches_nearest_extreme_rule(self) -> None:
        self.assertEqual(DemaRsiStrategy.bar_path(100.0, 102.0, 90.0, 95.0), (100.0, 102.0, 90.0, 95.0))
        self.assertEqual(DemaRsiStrategy.bar_path(100.0, 110.0, 98.0, 105.0), (100.0, 98.0, 110.0, 105.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        config = DemaRsiStrategyConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_length * 2 + config.rsi_length + config.rsi_smooth)

    def test_package_exports_and_local_discovery(self) -> None:
        import strategies.dema_rsi as package

        self.assertEqual(package.__all__, ["DemaRsiStrategy", "DemaRsiStrategyConfig"])
        resolved = resolve_strategy("dema_rsi", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DemaRsiStrategy)
        self.assertIs(resolved.config_cls, DemaRsiStrategyConfig)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('session',[True,False])
def test_exit_uses_actual_position_and_retries_despite_pending(session):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    obj=SimpleNamespace(signal_bar_type='bar',instrument=object(),
        config=SimpleNamespace(instrument_id='id',session_start_minute=0,session_end_minute=1440,use_session=True,max_hold_bars=168),
        _update_indicators=lambda _:(False,False),session_contains=lambda **k:session,
        portfolio=SimpleNamespace(is_net_long=lambda _:True,is_net_short=lambda _:False),
        _held_bars=0,_direction=0,_entry_price=100,_exit_pending=False,_risk_exit=Mock(return_value=True),
        _has_pending=lambda:True,cancel_all_orders=Mock(),close_all_positions=Mock(),
        _clear_position_state=Mock(),_submit_target_direction=Mock())
    bar=SimpleNamespace(bar_type='bar',close=scalar(95),ts_event=1)
    DemaRsiStrategy.on_bar(obj,bar)
    obj._risk_exit.return_value=False
    DemaRsiStrategy.on_bar(obj,bar)
    assert obj._direction==1 and obj._exit_pending
    assert obj.close_all_positions.call_count==2
    obj._clear_position_state.assert_not_called()
    obj._submit_target_direction.assert_not_called()


def test_reverse_adds_actual_position_quantity_to_new_target():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),id='strategy',
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:True),
        cache=SimpleNamespace(positions_open=Mock(return_value=[SimpleNamespace(quantity=2.5)])),
        _qty=Mock(return_value=3.5),order_factory=SimpleNamespace(market=Mock(return_value='order')),submit_order=Mock())
    assert DemaRsiStrategy._submit_target_direction(obj,1,100)
    obj._qty.assert_called_once_with(100,closing_quantity=2.5)
    obj.cache.positions_open.assert_called_once_with(instrument_id='id',strategy_id='strategy')
    obj.submit_order.assert_called_once_with('order')
