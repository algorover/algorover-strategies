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

from strategies.bb_upper_break_middle_close_long import (
    BbUpperBreakMiddleCloseLong,
    BbUpperBreakMiddleCloseLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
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
        config = BbUpperBreakMiddleCloseLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbUpperBreakMiddleCloseLong(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bb_mult, 2.0)

    def test_advance_synthetic_bars(self):
        config = BbUpperBreakMiddleCloseLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbUpperBreakMiddleCloseLong(config)
        price = 100.0
        result = None
        for i in range(30):
            price += 0.8 if i % 3 == 0 else -0.3
            result = strategy._advance(_bar(price, i + 1), trade=True)
        self.assertIsNotNone(result)
        basis, upper, lower = result
        self.assertGreater(upper, basis)
        self.assertLess(lower, basis)

    def _managed_strategy(self) -> BbUpperBreakMiddleCloseLong:
        strategy = BbUpperBreakMiddleCloseLong(
            BbUpperBreakMiddleCloseLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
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
                "strategies.bb_upper_break_middle_close_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_break_middle_close_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_break_middle_close_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_loss_stop_closes_actual_trade_id_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        strategy._advance = lambda bar, trade=True: (100.0, 110.0, 90.0)
        strategy._average_open_price = lambda: 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(is_net_long=lambda _instrument_id: True)
        with (
            patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio,
            patch.object(type(strategy), "cache", new_callable=PropertyMock) as mocked_cache,
        ):
            mocked_portfolio.return_value = portfolio
            mocked_cache.return_value = SimpleNamespace(
                orders_open=lambda **kwargs: [],
                orders_inflight=lambda **kwargs: [],
            )
            strategy.on_bar(_bar(95.0, 1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_manifest_has_single_v2_admission(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
