import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_monthly_sma_cross_flip import (
    DailyMonthlySmaCrossFlip,
    DailyMonthlySmaCrossFlipConfig,
)


class DailyMonthlySmaCrossFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DailyMonthlySmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.strategy = DailyMonthlySmaCrossFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.daily_sma_length, 7)
        self.assertEqual(self.config.monthly_sma_length, 5)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(40):
            close = 100.0 + i * 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 1:.2f}"),
                low=Price.from_str(f"{close - 1:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 86_400_000_000_000,
                ts_init=ts + i * 86_400_000_000_000,
            )
            entry_long, entry_short = self.strategy._advance(bar, trade=True)
            self.assertIsInstance(entry_long, bool)
            self.assertIsInstance(entry_short, bool)
        self.assertTrue(self.strategy._daily.initialized)
        self.assertTrue(self.strategy._monthly.initialized)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_holding_exit_without_cross_precedes_pending_guard():
    strategy = SimpleNamespace(signal_bar_type='bar', instrument=object(),
        config=SimpleNamespace(instrument_id='id', max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _: False), _held_bars=29,
        _advance=Mock(return_value=(False, False)), _has_pending=lambda: True,
        cancel_all_orders=Mock(), close_all_positions=Mock(), _enter=Mock())
    strategy._holding_limit_reached = MethodType(DailyMonthlySmaCrossFlip._holding_limit_reached, strategy)
    DailyMonthlySmaCrossFlip.on_bar(strategy, SimpleNamespace(bar_type='bar'))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._enter.assert_not_called()
    assert strategy._held_bars == 30
    strategy.portfolio.is_flat = lambda _: True
    assert not strategy._holding_limit_reached()
    assert strategy._held_bars == 0
