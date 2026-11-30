import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.box_breakout_silver_bullet_session import (
    BoxBreakoutSilverBulletSession,
    BoxBreakoutSilverBulletSessionConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(150),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BoxBreakoutSilverBulletSessionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        BoxBreakoutSilverBulletSession(config)

    def test_bar_history_ingests(self):
        config = BoxBreakoutSilverBulletSessionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BoxBreakoutSilverBulletSession(config)
        for i in range(5):
            strategy._ingest(_bar(100.0 + i, 90.0 + i, 95.0 + i, i + 1))
        self.assertEqual(len(strategy._bars), 3)

    def test_managed_sizing_counts_current_and_reserved_exposure(self):
        config = BoxBreakoutSilverBulletSessionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = BoxBreakoutSilverBulletSession(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.box_breakout_silver_bullet_session.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 30.0)

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.box_breakout_silver_bullet_session.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(
                rejection["error"]["code"], "order_sizing_exposure_limit_exceeded"
            )
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")


if __name__ == "__main__":
    unittest.main()
