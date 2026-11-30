import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from datetime import timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.bb_width_breakout_atr_bracket import (
    BbWidthBreakoutAtrBracket,
    BbWidthBreakoutAtrBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbWidthBreakoutAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbWidthBreakoutAtrBracket(config)
        self.assertEqual(strategy.config.risk_reward_ratio, 2.0)

    def test_advance_warmup_path(self):
        config = BbWidthBreakoutAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbWidthBreakoutAtrBracket(config)
        for index in range(1, 30):
            strategy._advance(_make_bar(100.0 + index * 0.3, index=index), trade=False)
        result = strategy._advance(_make_bar(110.0, index=30), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("consolidating", result)

    def _managed_strategy(self):
        strategy = BbWidthBreakoutAtrBracket(
            BbWidthBreakoutAtrBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_width_breakout_atr_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_width_breakout_atr_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_width_breakout_atr_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_brackets_use_actual_average_fill_and_package_version(self) -> None:
        strategy = self._managed_strategy()
        stub = SimpleNamespace(
            config=strategy.config,
            cache=SimpleNamespace(
                positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
            ),
            id="test-strategy",
            _entry_price=1.0,
            _risk_distance=10.0,
            _stop_price=90.0,
            _take_profit_price=120.0,
        )
        BbWidthBreakoutAtrBracket._refresh_brackets_from_position(stub, long=True)
        self.assertAlmostEqual(stub._entry_price, 100.0)
        self.assertAlmostEqual(stub._stop_price, 90.0)
        self.assertAlmostEqual(stub._take_profit_price, 120.0)
        BbWidthBreakoutAtrBracket._refresh_brackets_from_position(stub, long=False)
        self.assertAlmostEqual(stub._stop_price, 110.0)
        self.assertAlmostEqual(stub._take_profit_price, 80.0)
        resolved = resolve_strategy(
            "bb_width_breakout_atr_bracket",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbWidthBreakoutAtrBracket)


if __name__ == "__main__":
    unittest.main()
