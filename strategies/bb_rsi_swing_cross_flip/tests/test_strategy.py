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

from strategies.bb_rsi_swing_cross_flip import BbRsiSwingCrossFlip, BbRsiSwingCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbRsiSwingCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiSwingCrossFlip(config)
        self.assertEqual(strategy.config.rsi_oversold, 65.0)

    def test_advance_numeric_path(self) -> None:
        config = BbRsiSwingCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=8,
            rsi_length=4,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiSwingCrossFlip(config)
        bar_type = config.bar_type
        close = 200.0
        for index in range(25):
            close += 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.1:.4f}"),
                high=Price.from_str(f"{close + 0.4:.4f}"),
                low=Price.from_str(f"{close - 0.4:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("20"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar.close.as_double(), trade=False)
            if index >= 10:
                self.assertIsNotNone(result)

    def _managed_strategy(self) -> BbRsiSwingCrossFlip:
        strategy = BbRsiSwingCrossFlip(
            BbRsiSwingCrossFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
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

    def test_managed_sizing_counts_filled_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_swing_cross_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_swing_cross_flip.strategy.sizing_snapshot",
                return_value=(100.0, 60.0, 20.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_precision_rejection_is_not_minimum_rejection(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_swing_cross_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_loss_stop_closes_using_trade_id_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        strategy._has_pending = lambda: False
        strategy._advance = lambda close, trade=True: (100.0, 90.0, 50.0)
        strategy._prev_close = 100.0
        strategy._prev_lower = 90.0
        strategy._prev_upper = 110.0
        strategy._prev_rsi = 50.0
        strategy._average_open_price = lambda: 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        bar_type = strategy.config.bar_type
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("95.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("90.00"),
            close=Price.from_str("95.00"),
            volume=Quantity.from_str("20"),
            ts_event=1,
            ts_init=1,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_manifest_has_single_v2_admission(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
