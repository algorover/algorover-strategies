import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_adx_atr_reversal_flip import (
    BbRsiAdxAtrReversalFlip,
    BbRsiAdxAtrReversalFlipConfig,
)


class PackageTests(unittest.TestCase):
    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbRsiAdxAtrReversalFlip:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = BbRsiAdxAtrReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=max_equivalent_leverage,
        )
        strategy = BbRsiAdxAtrReversalFlip(config)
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
        config = BbRsiAdxAtrReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BbRsiAdxAtrReversalFlip(config)
        self.assertEqual(strategy.config.adx_max_entry, 20.0)

    def test_advance_numeric_path(self) -> None:
        config = BbRsiAdxAtrReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema1_length=8,
            ema2_length=6,
            bb_length=5,
            rsi_length=5,
            atr_length=3,
            atr_lookback=3,
            adx_di_length=3,
            adx_smooth=3,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BbRsiAdxAtrReversalFlip(config)
        bar_type = config.bar_type
        close = 400.0
        for index in range(30):
            close += 0.4
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.15:.4f}"),
                high=Price.from_str(f"{close + 0.5:.4f}"),
                low=Price.from_str(f"{close - 0.5:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("25"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 20:
                self.assertIsNotNone(result)

    def test_existing_position_or_reserved_order_blocks_opening(self) -> None:
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bb_rsi_adx_atr_reversal_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_adx_atr_reversal_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_adx_atr_reversal_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_adx_atr_reversal_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")


if __name__ == "__main__":
    unittest.main()
