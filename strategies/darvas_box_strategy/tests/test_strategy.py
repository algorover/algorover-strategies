import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.darvas_box_strategy import DarvasBoxStrategy
from strategies.darvas_box_strategy import DarvasBoxStrategyConfig
from strategies.darvas_box_strategy.strategy import _DarvasBoxState
from strategies.darvas_box_strategy.strategy import _Signal


class DarvasBoxStateTest(unittest.TestCase):
    def test_confirms_box_after_required_quiet_bars(self) -> None:
        state = _DarvasBoxState(5)
        bars = [
            (8.0, 6.0, 7.0),
            (9.0, 6.0, 8.0),
            (10.0, 6.0, 9.0),
            (9.0, 6.0, 8.0),
            (8.0, 6.0, 7.0),
            (11.0, 5.0, 10.0),
            (10.0, 6.0, 9.0),
            (9.0, 7.0, 8.0),
        ]
        for bar in bars:
            self.assertIsNone(state.update(*bar))
            self.assertIsNone(state.top)

        self.assertIsNone(state.update(8.0, 6.0, 7.0))
        self.assertEqual(state.top, 11.0)
        self.assertEqual(state.bottom, 5.0)

    def test_emits_strict_crossings_and_keeps_box_levels(self) -> None:
        state = _DarvasBoxState(5)
        for bar in [
            (8.0, 6.0, 7.0),
            (9.0, 6.0, 8.0),
            (10.0, 6.0, 9.0),
            (9.0, 6.0, 8.0),
            (8.0, 6.0, 7.0),
            (11.0, 5.0, 10.0),
            (10.0, 6.0, 9.0),
            (9.0, 7.0, 8.0),
            (8.0, 6.0, 7.0),
            (10.5, 6.0, 10.5),
        ]:
            self.assertIsNone(state.update(*bar))

        self.assertIs(state.update(12.0, 6.0, 11.5), _Signal.LONG)
        self.assertIs(state.update(6.0, 4.0, 4.5), _Signal.SHORT)
        self.assertEqual((state.top, state.bottom), (11.0, 5.0))

    def test_rejects_lengths_that_pine_windows_cannot_represent(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 3"):
            _DarvasBoxState(2)


class DarvasBoxDiscoveryTest(unittest.TestCase):
    def test_builds_daily_signal_bars_from_source_hourly_bars(self) -> None:
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        config = DarvasBoxStrategyConfig(
            instrument_id=instrument_id,
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        strategy = DarvasBoxStrategy(config)
        self.assertEqual(
            str(strategy.signal_bar_type),
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-INTERNAL",
        )
        self.assertEqual(
            str(strategy.composite_bar_type),
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-INTERNAL@1-HOUR-EXTERNAL",
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.darvas_box_strategy as package

        config_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(config_types, [DarvasBoxStrategyConfig])
        self.assertEqual(strategy_types, [DarvasBoxStrategy])

    def test_resolve_strategy_discovers_package(self) -> None:
        resolved = resolve_strategy("darvas_box_strategy", strategies_root=__import__("pathlib").Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DarvasBoxStrategy)
        self.assertIs(resolved.config_cls, DarvasBoxStrategyConfig)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_timeout_precedes_absent_cross():
    from strategies.darvas_box_strategy import DarvasBoxStrategy
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _:False),_held_bars=29,_update_state=Mock(return_value=None),
        cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DarvasBoxStrategy._holding_limit_reached,strategy)
    DarvasBoxStrategy.on_bar(strategy,SimpleNamespace(bar_type='bar'))
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)


def test_reversal_passes_actual_closing_quantity():
    from strategies.darvas_box_strategy import DarvasBoxStrategy
    from nautilus_trader.model.enums import OrderSide
    strategy=SimpleNamespace(instrument=object(),id='s',config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_short=lambda _:True,is_net_long=lambda _:False),
        cache=SimpleNamespace(positions_open=lambda **_: [SimpleNamespace(quantity=SimpleNamespace(as_double=lambda:7.))]),
        _qty=Mock(return_value=None))
    DarvasBoxStrategy._enter(strategy,OrderSide.BUY,100)
    strategy._qty.assert_called_once_with(100,closing_quantity=7.)
