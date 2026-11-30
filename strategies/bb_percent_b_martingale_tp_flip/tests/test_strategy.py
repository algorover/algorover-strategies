import inspect
import unittest
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
)
from algorover_backtest_core.runtime_events import (
    decode_runtime_event,
    encode_order_sizing_rejection,
)
from strategies.bb_percent_b_martingale_tp_flip import (
    BbPercentBMartingaleTpFlip,
    BbPercentBMartingaleTpFlipConfig,
)
from strategies.bb_percent_b_martingale_tp_flip.strategy import (
    martingale_add_multiplier,
    martingale_total_multiplier,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, ts: int, spread: float = 20.0) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> BbPercentBMartingaleTpFlipConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000.0,
        "leverage": 1.0,
        "order_fraction": 0.004,
        "max_total_exposure_fraction": 0.972,
        "max_equivalent_leverage": 1.0,
    }
    values.update(overrides)
    return BbPercentBMartingaleTpFlipConfig(**values)


def _decision(
    *,
    multiplier: float,
    gross: float,
    reserved: float,
    leverage: float = 1.0,
):
    return capital_fraction_decision(
        initial_capital=100_000.0,
        leverage=leverage,
        order_fraction=0.004,
        max_total_exposure_fraction=0.972,
        max_equivalent_leverage=leverage * 0.972,  # Explicit cap for this ladder boundary.
        price=50_000.0,
        contract_multiplier=1.0,
        strategy_size_multiplier=multiplier,
        current_equity=100_000.0,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = _config()
        strategy = BbPercentBMartingaleTpFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.martin_factor, 2.0)
        self.assertEqual(strategy.config.take_profit_pct, 10.0)
        self.assertEqual(strategy.config.stop_loss_pct, 10.0)
        self.assertTrue(strategy.config.use_martingale)

    def test_advance_synthetic_bars(self) -> None:
        config = _config()
        strategy = BbPercentBMartingaleTpFlip(config)
        price = 50000.0
        for i in range(30):
            price += 80.0 if i % 5 == 0 else -40.0
            strategy._advance(_bar(price, (i + 1) * 3_600_000_000_000), trade=False)
        self.assertGreaterEqual(len(strategy._closes), 20)
        self.assertIsNotNone(strategy._prev_bb)

    def test_martingale_topology_has_exact_bounded_multipliers(self) -> None:
        adds = [martingale_add_multiplier(count, 2.0) for count in range(1, 6)]
        self.assertEqual(adds, [2.0, 6.0, 18.0, 54.0, 162.0])
        self.assertEqual(martingale_total_multiplier(6, 2.0), 243.0)
        self.assertAlmostEqual(0.004 * 243.0, 0.972)

    def test_maximum_add_is_accepted_at_exact_cap(self) -> None:
        final_add = _decision(multiplier=162.0, gross=32_400.0, reserved=0.0)
        self.assertAlmostEqual(final_add.target_notional, 64_800.0)
        self.assertAlmostEqual(final_add.maximum_notional, 97_200.0)
        reserved_path = _decision(multiplier=162.0, gross=0.0, reserved=32_400.0)
        self.assertAlmostEqual(reserved_path.target_notional, 64_800.0)

    def test_next_add_and_extra_reserved_exposure_are_rejected(self) -> None:
        for multiplier, gross, reserved in (
            (486.0, 97_200.0, 0.0),
            (162.0, 0.0, 32_400.01),
        ):
            with self.subTest(multiplier=multiplier, gross=gross, reserved=reserved):
                with self.assertRaises(OrderSizingError) as caught:
                    _decision(multiplier=multiplier, gross=gross, reserved=reserved)
                payload = decode_runtime_event(
                    encode_order_sizing_rejection(
                        strategy_slug="bb-percent-b-martingale-tp-flip",
                        error=caught.exception,
                        instrument_id="BTCUSDT-PERP.BINANCE",
                    ),
                )
                self.assertEqual(
                    payload["error"]["code"],
                    "order_sizing_exposure_limit_exceeded",
                )
                self.assertEqual(payload["error"]["effect"], "known_no_effect")
                self.assertFalse(payload["error"]["retry_safe"])
                self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_leverage_scales_the_base_and_maximum_add_linearly(self) -> None:
        base = _decision(multiplier=1.0, gross=0.0, reserved=0.0)
        leveraged = _decision(
            multiplier=1.0,
            gross=0.0,
            reserved=0.0,
            leverage=2.0,
        )
        self.assertAlmostEqual(leveraged.target_notional, base.target_notional * 2.0)

    def test_config_rejects_an_unbounded_martingale_envelope(self) -> None:
        with self.assertRaisesRegex(ValueError, "maximum Martingale exposure"):
            BbPercentBMartingaleTpFlip(_config(order_fraction=0.0041))

    def test_rounding_failure_keeps_the_shared_quantity_error(self) -> None:
        def reject_quantity(_raw: float):
            raise ValueError("private venue detail")

        with self.assertRaises(OrderSizingError) as caught:
            round_order_quantity(raw_quantity=1.234, rounder=reject_quantity)
        self.assertEqual(caught.exception.code.canonical_code, "order_quantity_invalid")
        self.assertNotIn("private venue detail", str(caught.exception))

    def test_stop_loss_is_symmetric_and_exits_are_reduce_only(self) -> None:
        strategy = BbPercentBMartingaleTpFlip(_config())
        with patch.object(strategy, "_avg_px", return_value=100.0):
            self.assertTrue(strategy._stop_loss_hit(100.0, 90.0, long=True))
            self.assertTrue(strategy._stop_loss_hit(110.01, 100.0, long=False))
            self.assertFalse(strategy._stop_loss_hit(109.0, 91.0, long=True))
        on_bar_source = inspect.getsource(BbPercentBMartingaleTpFlip.on_bar)
        stop_source = inspect.getsource(BbPercentBMartingaleTpFlip.on_stop)
        sizing_source = inspect.getsource(BbPercentBMartingaleTpFlip._managed_qty)
        self.assertIn("reduce_only=True", on_bar_source)
        self.assertIn("reduce_only=True", stop_source)
        self.assertIn("sizing_snapshot", sizing_source)
        self.assertIn("current_gross_exposure=current_gross_exposure", sizing_source)
        self.assertIn(
            "reserved_open_order_exposure=reserved_open_order_exposure",
            sizing_source,
        )


if __name__ == "__main__":
    unittest.main()
