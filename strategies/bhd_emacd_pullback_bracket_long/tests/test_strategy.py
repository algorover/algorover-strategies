import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bhd_emacd_pullback_bracket_long import (
    BhdEmacdPullbackBracketLong,
    BhdEmacdPullbackBracketLongConfig,
)


def _hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BhdEmacdPullbackBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BhdEmacdPullbackBracketLong(config)
        self.assertEqual(strategy.config.ema_fast, 50)

    def test_advance_runs_without_exception(self) -> None:
        strategy = BhdEmacdPullbackBracketLong(
            BhdEmacdPullbackBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                ema_fast=5,
                ema_slow=8,
                emacd_signal=5,
                rsi_length=5,
                bhd_length=5,
                initial_capital=100000.0,
                order_fraction=0.3,
            )
        )
        price = 100.0
        for i in range(30):
            price += 0.5 if i % 3 else -0.3
            strategy._advance(
                _hour_bar(price - 0.2, price + 0.5, price - 0.5, price, i * 3_600_000_000_000),
                trade=False,
            )

    def _managed_strategy(self) -> BhdEmacdPullbackBracketLong:
        strategy = BhdEmacdPullbackBracketLong(BhdEmacdPullbackBracketLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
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

    def test_managed_sizing_rejects_current_or_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bhd_emacd_pullback_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")

    def test_managed_flat_sizing_uses_current_equity_and_multiplier(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bhd_emacd_pullback_bracket_long.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["actual_notional"], 30.0)

    def test_bracket_exit_is_reduce_only_and_prevents_same_bar_reentry(self) -> None:
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        portfolio = SimpleNamespace(is_net_long=lambda _instrument: True)
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            close=SimpleNamespace(as_double=lambda: 125.0),
        )
        with (
            patch.object(strategy, "_advance", return_value={"entry": True, "bhd_unit": 10.0}),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(BhdEmacdPullbackBracketLong, "portfolio", new_callable=PropertyMock, return_value=portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(bar)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertIsNone(strategy._entry_price)


if __name__ == "__main__":
    unittest.main()
