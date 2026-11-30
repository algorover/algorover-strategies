import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_atr_rr075_mean_revert_bracket import (
    BbRsiAtrRr075MeanRevertBracket,
    BbRsiAtrRr075MeanRevertBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(i: int, close: float, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.2f}"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbRsiAtrRr075MeanRevertBracket:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = BbRsiAtrRr075MeanRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=max_equivalent_leverage,
        )
        strategy = BbRsiAtrRr075MeanRevertBracket(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_rejection(self, output: StringIO, expected_code: str) -> None:
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], expected_code)
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_config_constructs(self) -> None:
        config = BbRsiAtrRr075MeanRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        self.assertEqual(BbRsiAtrRr075MeanRevertBracket(config).config.rr_ratio, 0.75)

    def test_advance_smoke(self) -> None:
        config = BbRsiAtrRr075MeanRevertBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            bb_length=20,
            rsi_length=14,
            atr_length=14,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BbRsiAtrRr075MeanRevertBracket(config)
        n_bars = min(3000, config.warmup_days * 24)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 7 - 3) * 25.0
            long_sig, short_sig = strategy._advance(_bar(i, price), trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)

    def test_existing_position_or_reserved_order_blocks_opening(self) -> None:
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bb_rsi_atr_rr075_mean_revert_bracket.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_leverage_uses_contract_multiplier_and_emits_approval(self) -> None:
        strategy = self._managed_strategy(leverage=2.0, max_equivalent_leverage=2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_atr_rr075_mean_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 60.0)
        self.assertEqual(payload["context"]["actual_notional"], 60.0)

    def test_rounding_and_minimum_errors_keep_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("2.000")
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_atr_rr075_mean_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_size_below_minimum")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_atr_rr075_mean_revert_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")


if __name__ == "__main__":
    unittest.main()
