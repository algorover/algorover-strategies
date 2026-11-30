import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.big_red_candle_breakout_buy_long import (
    BigRedCandleBreakoutBuyLong,
    BigRedCandleBreakoutBuyLongConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = BigRedCandleBreakoutBuyLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            min_range_pct=0.001,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        self.strategy = BigRedCandleBreakoutBuyLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        price = 60000.0
        for index in range(12):
            if index == 2:
                bar = _bar(self.bar_type, 60100.0, 60150.0, 59800.0, 59850.0, index)
            elif index == 5:
                bar = _bar(self.bar_type, 59880.0, 59950.0, 59750.0, 59900.0, index)
            else:
                bar = _bar(self.bar_type, price, price + 50.0, price - 50.0, price, index)
            result = self.strategy._advance(bar, trade=False)
            self.assertIsNotNone(result)
            if index == 5:
                self.assertTrue(result["buy"])

    def _managed_strategy(self):
        strategy = BigRedCandleBreakoutBuyLong(BigRedCandleBreakoutBuyLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_rejects_filled_or_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.big_red_candle_breakout_buy_long.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.big_red_candle_breakout_buy_long.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_bracket_exit_is_reduce_only_and_clears_levels(self):
        strategy = self._managed_strategy()
        strategy._refresh_brackets(100.0)
        with patch.object(strategy, "close_all_positions") as close:
            self.assertTrue(strategy._check_brackets(100.0, 99.0, 100.1, True))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        self.assertEqual(strategy._stop_price, 0.0)
        self.assertEqual(strategy._take_profit_price, 0.0)


if __name__ == "__main__":
    unittest.main()
