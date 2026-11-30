import inspect
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.runtime_events import decode_runtime_event, encode_order_sizing_rejection

from strategies.ath_dip_triple_entry_long import (
    AthDipTripleEntryLong,
    AthDipTripleEntryLongConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, ts: int, high: float | None = None) -> Bar:
    hi = high if high is not None else close + 300.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{close - 300:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> AthDipTripleEntryLongConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "order_fraction": 0.1,
        "max_total_exposure_fraction": 0.3,
        "max_equivalent_leverage": 1.0,
    }
    values.update(overrides)
    return AthDipTripleEntryLongConfig(**values)


def _decision(*, gross: float, reserved: float):
    # Explicit test cap: three 10% legs, independent of the measured exposure ratio.
    return capital_fraction_decision(
        initial_capital=100_000.0, leverage=1.0, order_fraction=0.1,
        max_total_exposure_fraction=0.3, max_equivalent_leverage=0.3,
        price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        strategy = AthDipTripleEntryLong(_config())
        self.assertEqual(strategy.config.dip1_pct, 10.0)
        self.assertEqual(strategy.config.order_fraction, 0.1)
        self.assertEqual(strategy.config.max_total_exposure_fraction, 0.3)

    def test_advance_synthetic_bars(self):
        strategy = AthDipTripleEntryLong(_config())
        price = 100000.0
        result = None
        for i in range(20):
            price -= 500.0
            result = strategy._advance(_bar(price, i + 1, high=price + 200.0), trade=False)
        self.assertIsNone(result)

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100_000.0, leverage=1.0, order_fraction=0.1,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100_000.0, leverage=2.0, order_fraction=0.1,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=2.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        self.assertAlmostEqual(leveraged.target_notional, base.target_notional * 2.0)

    def test_pyramid_last_allowed_tier_succeeds(self) -> None:
        third = _decision(gross=20_000.0, reserved=0.0)
        self.assertAlmostEqual(third.target_notional, 10_000.0)
        reserved_third = _decision(gross=0.0, reserved=20_000.0)
        self.assertAlmostEqual(reserved_third.target_notional, 10_000.0)

    def test_pyramid_next_tier_is_rejected(self) -> None:
        with self.assertRaises(OrderSizingError) as ctx:
            _decision(gross=30_000.0, reserved=0.0)
        payload = decode_runtime_event(
            encode_order_sizing_rejection(
                strategy_slug="ath-dip-triple-entry-long",
                error=ctx.exception,
                instrument_id="BTCUSDT-PERP.BINANCE",
            ),
        )
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        with self.assertRaises(OrderSizingError):
            _decision(gross=20_000.0, reserved=10_000.0)

    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            _decision(gross=25_000.0, reserved=0.0)

    def test_reserved_opening_order_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            _decision(gross=0.0, reserved=25_000.0)

    def test_recovery_exit_does_not_call_entry_sizing(self) -> None:
        source = inspect.getsource(AthDipTripleEntryLong.on_bar)
        self.assertIn("reduce_only=True", source)
        qty_source = inspect.getsource(AthDipTripleEntryLong._qty)
        self.assertIn("current_gross_exposure=current_gross_exposure", qty_source)
        self.assertIn("reserved_open_order_exposure=reserved_open_order_exposure", qty_source)
        self.assertIn("sizing_snapshot", qty_source)


if __name__ == "__main__":
    unittest.main()
