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

from strategies.bb_rsi_zone_cross_flip import BbRsiZoneCrossFlip, BbRsiZoneCrossFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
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
        config = BbRsiZoneCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiZoneCrossFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.rsi_long_low, 60.0)
        self.assertEqual(strategy.config.rsi_short_high, 40.0)

    def test_advance_synthetic_bars(self):
        config = BbRsiZoneCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiZoneCrossFlip(config)
        price = 100.0
        result = None
        for i in range(40):
            price += 0.6 if i % 2 == 0 else -0.25
            result = strategy._advance(_bar(price, i + 1), trade=True)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 4)

    def _managed_strategy(self) -> BbRsiZoneCrossFlip:
        strategy = BbRsiZoneCrossFlip(
            BbRsiZoneCrossFlipConfig(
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

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_zone_cross_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_zone_cross_flip.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_zone_cross_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_loss_stop_closes_actual_trade_id_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        strategy._advance = lambda bar, trade=True: (False, False, False, False)
        strategy._has_pending = lambda: False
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
            volume=Quantity.from_str("1.000"),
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
