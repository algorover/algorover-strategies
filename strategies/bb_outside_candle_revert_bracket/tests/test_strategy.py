import unittest
import json
from contextlib import redirect_stdout
from datetime import datetime
from datetime import timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.bb_outside_candle_revert_bracket import (
    BbOutsideCandleRevertBracket,
    BbOutsideCandleRevertBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(
    *,
    index: int,
    open_: float,
    high: float,
    low: float,
    close: float,
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbOutsideCandleRevertBracket:
        config = BbOutsideCandleRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=max_equivalent_leverage,
        )
        strategy = BbOutsideCandleRevertBracket(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_rejection(self, output: StringIO, expected_code: str) -> None:
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], expected_code)
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret", line.lower())

    def _assert_exposure_rejection(self, output: StringIO) -> None:
        self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_config_constructs(self):
        config = BbOutsideCandleRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbOutsideCandleRevertBracket(config)
        self.assertEqual(strategy.config.bb_mult, 1.5)

    def test_advance_warmup_path(self):
        config = BbOutsideCandleRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbOutsideCandleRevertBracket(config)
        for index in range(1, 26):
            close = 100.0 + (index % 5) * 0.2
            strategy._advance(
                _make_bar(index=index, open_=close, high=close + 1, low=close - 1, close=close),
                trade=False,
            )
        result = strategy._advance(
            _make_bar(index=26, open_=101.0, high=102.0, low=100.0, close=101.5),
            trade=True,
        )
        self.assertIsNotNone(result)

    def test_existing_position_exposure_rejects_another_opening(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_exposure_rejection(output)

    def test_reserved_opening_exposure_rejects_another_opening(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_exposure_rejection(output)

    def test_flat_account_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_leverage_scales_target_notional_linearly(self):
        strategy = self._managed_strategy(
            leverage=2.0,
            max_equivalent_leverage=2.0,
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["context"]["target_notional"], 60.0)

    def test_minimum_quantity_rejection_preserves_shared_code(self):
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("2.000")
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_size_below_minimum")

    def test_rounding_failure_is_not_mislabeled_as_minimum_rejection(self):
        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_candle_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")

    def test_failed_sizing_clears_prepared_trade_levels(self):
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        strategy._stop_price = 110.0
        strategy._take_profit_price = 70.0
        strategy._breakeven_level = 80.0
        strategy._stop_at_breakeven = True
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(OrderSide.SELL, 100.0))
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual(strategy._stop_price, 0.0)
        self.assertEqual(strategy._take_profit_price, 0.0)
        self.assertEqual(strategy._breakeven_level, 0.0)
        self.assertFalse(strategy._stop_at_breakeven)


if __name__ == "__main__":
    unittest.main()
