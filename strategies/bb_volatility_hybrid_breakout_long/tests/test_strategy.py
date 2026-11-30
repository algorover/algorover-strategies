import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_volatility_hybrid_breakout_long import (
    BbVolatilityHybridBreakoutLong,
    BbVolatilityHybridBreakoutLongConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = BbVolatilityHybridBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=5,
            sma_fast=3,
            sma_slow=5,
            volume_avg_length=5,
            atr_length=5,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.strategy = BbVolatilityHybridBreakoutLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.volume_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(30):
            close += 20.0
            bar = _bar(
                self.bar_type,
                open_=close - 5.0,
                high=close + 30.0,
                low=close - 30.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 4:
                self.assertIsNone(result)

    def _managed_strategy(self) -> BbVolatilityHybridBreakoutLong:
        strategy = BbVolatilityHybridBreakoutLong(
            BbVolatilityHybridBreakoutLongConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_volatility_hybrid_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["current_equity"], 100.0)

        output = StringIO()
        with (
            patch(
                "strategies.bb_volatility_hybrid_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 60.0, 20.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_precision_rejection_uses_shared_code(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_volatility_hybrid_breakout_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_atr_bracket_anchors_to_actual_average_fill(self) -> None:
        strategy = self._managed_strategy()
        strategy._advance = lambda bar, trade=True: {"buy": False, "sell": False, "atr": 2.0}
        strategy._average_open_price = lambda: 100.0
        strategy._has_pending = lambda: False
        strategy._stop_price = None
        strategy._take_profit_price = None
        strategy._entry_atr = 2.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(is_net_long=lambda _instrument_id: True)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(self.bar_type, 98.0, 101.0, 96.0, 98.0, 1))
        self.assertEqual(strategy._stop_price, None)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_manifest_has_single_v2_admission(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
