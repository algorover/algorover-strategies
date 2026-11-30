import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from strategies.bb200_macd_ema_stack_long import Bb200MacdEmaStackLong, Bb200MacdEmaStackLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    low = close - 100.0
    high = close + 100.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Bb200MacdEmaStackLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = Bb200MacdEmaStackLong(config)
        self.assertEqual(strategy.config.bb_length, 200)

    def test_advance_synthetic_bars(self) -> None:
        config = Bb200MacdEmaStackLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = Bb200MacdEmaStackLong(config)
        price = 60000.0
        for i in range(210):
            price += 150.0 if i % 2 == 0 else -120.0
            result = strategy._advance(_bar(price, i + 1), trade=False)
        self.assertIsNone(result)

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=60000.0,
                contract_multiplier=1.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=80000.0,
            )

    def test_managed_sizing_scales_with_leverage(self) -> None:
        strategy = Bb200MacdEmaStackLong(
            Bb200MacdEmaStackLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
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


if __name__ == "__main__":
    unittest.main()
