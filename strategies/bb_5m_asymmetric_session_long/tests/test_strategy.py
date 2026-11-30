import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from strategies.bb_5m_asymmetric_session_long import (
    Bb5mAsymmetricSessionLong,
    Bb5mAsymmetricSessionLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Bb5mAsymmetricSessionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = Bb5mAsymmetricSessionLong(config)
        self.assertEqual(strategy.config.length, 100)

    def test_advance_synthetic_bars(self):
        config = Bb5mAsymmetricSessionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = Bb5mAsymmetricSessionLong(config)
        price = 100.0
        for i in range(110):
            price += 0.2 if i % 2 == 0 else -0.1
            result = strategy._advance(price, trade=False)
        self.assertIsNotNone(result)
        self.assertIsNotNone(strategy._prev_close)

    def test_existing_position_rejects_second_opening(self):
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                contract_multiplier=1.0,
                current_equity=100000.0,
                current_gross_exposure=80000.0,
                reserved_open_order_exposure=0.0,
            )

    def test_managed_sizing_scales_with_leverage(self):
        strategy = Bb5mAsymmetricSessionLong(
            Bb5mAsymmetricSessionLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                initial_capital=1_000.0,
                leverage=2.0,
                order_fraction=0.25,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._qty(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)

    def test_session_exit_waits_until_after_close_hour(self):
        config = Bb5mAsymmetricSessionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            session_close_hour=15,
        )
        strategy = Bb5mAsymmetricSessionLong(config)
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
        at_open = Bar(
            bar_type=bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("99.00"),
            close=Price.from_str("100.00"),
            volume=Quantity.from_str("1.000"),
            ts_event=int(datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc).timestamp() * 1e9),
            ts_init=int(datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc).timestamp() * 1e9),
        )
        after_open = Bar(
            bar_type=bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("99.00"),
            close=Price.from_str("100.00"),
            volume=Quantity.from_str("1.000"),
            ts_event=int(datetime(2024, 1, 2, 15, 5, tzinfo=timezone.utc).timestamp() * 1e9),
            ts_init=int(datetime(2024, 1, 2, 15, 5, tzinfo=timezone.utc).timestamp() * 1e9),
        )
        self.assertFalse(strategy._session_exit(at_open))
        self.assertTrue(strategy._session_exit(after_open))


if __name__ == "__main__":
    unittest.main()
