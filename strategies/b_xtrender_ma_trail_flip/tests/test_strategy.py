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
from strategies.b_xtrender_ma_trail_flip import BXtrenderMaTrailFlip, BXtrenderMaTrailFlipConfig
from strategies.b_xtrender_ma_trail_flip.strategy import _stance_signals


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class BXtrenderMaTrailFlipTests(unittest.TestCase):
    def test_config_defaults(self):
        config = BXtrenderMaTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BXtrenderMaTrailFlip(config)
        self.assertEqual(strategy.config.short_l1, 5)
        self.assertEqual(strategy.config.trail_pct, 20.0)

    def test_stance_signals(self):
        long_sig, close_long, short_sig, close_short = _stance_signals(
            1.0, 2.0, 110.0, 100.0, use_ma_filter=True,
        )
        self.assertTrue(long_sig)
        self.assertFalse(close_long)
        self.assertFalse(short_sig)
        self.assertTrue(close_short)

    def test_advance_synthetic_bars(self):
        config = BXtrenderMaTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            warmup_days=250,
        )
        strategy = BXtrenderMaTrailFlip(config)
        price = 50000.0
        for i in range(260):
            price += 10.0
            strategy._advance(_bar(price, i + 1), trade=False)

    def test_existing_position_rejects_second_opening(self):
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=50000.0,
                current_equity=100000.0,
                current_gross_exposure=80000.0,
                reserved_open_order_exposure=0.0,
            )

    def test_managed_sizing_scales_with_leverage(self):
        strategy = BXtrenderMaTrailFlip(
            BXtrenderMaTrailFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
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
