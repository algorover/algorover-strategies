import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_prev_below_donchian_bracket_long import (
    BbPrevBelowDonchianBracketLong,
    BbPrevBelowDonchianBracketLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.5:.2f}"),
        low=Price.from_str(f"{close - 1.5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self) -> BbPrevBelowDonchianBracketLongConfig:
        return BbPrevBelowDonchianBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )

    def _managed_strategy(self) -> BbPrevBelowDonchianBracketLong:
        strategy = BbPrevBelowDonchianBracketLong(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_config_constructs(self):
        config = self._config()
        strategy = BbPrevBelowDonchianBracketLong(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bracket_length, 10)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbPrevBelowDonchianBracketLong(config)
        result = None
        price = 100.0
        for i in range(30):
            price += 0.9 if i % 4 == 0 else -0.35
            result = strategy._advance(_bar(price, i + 1), trade=True)
        self.assertIsNotNone(result)
        long_sig, stop_level, profit_level = result
        self.assertIsInstance(long_sig, bool)
        self.assertGreater(profit_level, stop_level)

    def test_existing_position_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_prev_below_donchian_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_reserved_opening_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_prev_below_donchian_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_flat_account_uses_multiplier_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_prev_below_donchian_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)


if __name__ == "__main__":
    unittest.main()
