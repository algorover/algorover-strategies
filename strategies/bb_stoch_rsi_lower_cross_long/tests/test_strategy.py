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

from strategies.bb_stoch_rsi_lower_cross_long import (
    BbStochRsiLowerCrossLong,
    BbStochRsiLowerCrossLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 20:.2f}"),
        high=Price.from_str(f"{close + 40:.2f}"),
        low=Price.from_str(f"{close - 40:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbStochRsiLowerCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbStochRsiLowerCrossLong(config)
        self.assertEqual(strategy.config.bb_length, 2400)
        self.assertEqual(strategy.config.rsi_length, 672)

    def test_advance_numeric_path(self) -> None:
        config = BbStochRsiLowerCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=8,
            rsi_length=5,
            stoch_length=5,
            smooth_k=2,
            smooth_d=2,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbStochRsiLowerCrossLong(config)
        close = 50000.0
        last = None
        for index in range(40):
            close += 80.0 if index % 3 else -120.0
            last = strategy._advance(_bar(close, index + 1), trade=False)
        self.assertIsNotNone(last)
        self.assertEqual(last, (False, False))

    def _managed_strategy(self) -> BbStochRsiLowerCrossLong:
        strategy = BbStochRsiLowerCrossLong(
            BbStochRsiLowerCrossLongConfig(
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
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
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
                "strategies.bb_stoch_rsi_lower_cross_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            patch.object(type(strategy), "order_factory", new_callable=PropertyMock) as factory,
            redirect_stdout(output),
        ):
            factory.return_value = SimpleNamespace(market=lambda **kwargs: kwargs)
            strategy.submit_order = lambda order: None
            self.assertTrue(strategy._enter(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["current_equity"], 100.0)

        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_rsi_lower_cross_long.strategy.sizing_snapshot",
                return_value=(100.0, 60.0, 20.0),
            ),
            redirect_stdout(output),
        ):
            self.assertFalse(strategy._enter(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_precision_rejection_uses_order_quantity_invalid(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_rsi_lower_cross_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertFalse(strategy._enter(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_loss_exit_uses_actual_position_entry_and_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        strategy._advance = lambda bar, trade: (False, False)
        strategy._has_pending = lambda: False
        closed = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs),
        )
        position = SimpleNamespace(avg_px_open=100.0)
        with (
            patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as portfolio,
            patch.object(
                type(strategy),
                "cache",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(positions_open=lambda **kwargs: [position]),
            ),
        ):
            portfolio.return_value = SimpleNamespace(
                is_net_long=lambda instrument_id: True,
            )
            strategy.on_bar(_bar(95.0, 1))
        self.assertEqual(
            closed,
            [(strategy.config.instrument_id, {"reduce_only": True})],
        )

    def test_manifest_has_single_v2_admission(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
