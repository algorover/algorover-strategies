import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bb_rsi_heikin_ashi_breakout_long import (
    BbRsiHeikinAshiBreakoutLong,
    BbRsiHeikinAshiBreakoutLongConfig,
)


def _bar(close: float, ts: int, open_offset: float = 0.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")
    open_ = close + open_offset
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 50:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiHeikinAshiBreakoutLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbRsiHeikinAshiBreakoutLong(config)
        self.assertEqual(getattr(strategy.config, "bb_length"), 20)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbRsiHeikinAshiBreakoutLong(config)
        for i in range(40):
            strategy._advance(_bar(50000.0 + i * 200.0, i + 1, open_offset=-10.0), trade=False)

    def _managed_strategy(self):
        strategy = BbRsiHeikinAshiBreakoutLong(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_heikin_ashi_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_heikin_ashi_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(ValueError("precision rejected"))
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_heikin_ashi_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_real_loss_stop_is_positive(self):
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        self.assertGreater(strategy.config.stop_loss_pct, 0.0)

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_heikin_ashi_breakout_long",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiHeikinAshiBreakoutLong)


if __name__ == "__main__":
    unittest.main()
