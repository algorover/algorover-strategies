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
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bb_rsi_stoch_mfi_latch_long import BbRsiStochMfiLatchLong, BbRsiStochMfiLatchLongConfig


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = BbRsiStochMfiLatchLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=10,
            rsi_length=3,
            stoch_length=5,
            mfi_length=5,
            mfi_ema_length=3,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.strategy = BbRsiStochMfiLatchLong(self.config)

    def _managed_strategy(self):
        strategy = BbRsiStochMfiLatchLong(
            BbRsiStochMfiLatchLongConfig(
                instrument_id=self.config.instrument_id,
                bar_type=self.config.bar_type,
                bb_length=10,
                rsi_length=3,
                stoch_length=5,
                mfi_length=5,
                mfi_ema_length=3,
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

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.bb_mult, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 40000.0
        for index in range(40):
            close += 300.0 if index % 2 else -500.0
            bar = _bar(self.bar_type, close + 400.0, close - 400.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 30:
                self.assertIsNotNone(result)

    def test_managed_sizing_uses_exposure_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_stoch_mfi_latch_long.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_stoch_mfi_latch_long.strategy.sizing_snapshot",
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
                "strategies.bb_rsi_stoch_mfi_latch_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_positive_loss_stop_and_package_version(self) -> None:
        strategy = self._managed_strategy()
        self.assertGreater(strategy.config.stop_loss_pct, 0.0)
        self.assertLess(100.0 * (1.0 - float(strategy.config.stop_loss_pct) / 100.0), 100.0)
        resolved = resolve_strategy(
            "bb_rsi_stoch_mfi_latch_long",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiStochMfiLatchLong)

    def test_loss_stop_uses_actual_average_fill_and_closes_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._average_open_price = lambda: 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs),
        )
        portfolio = SimpleNamespace(is_net_long=lambda _instrument_id: True)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(self.bar_type, high=101.0, low=90.0, close=95.0, ts=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])


if __name__ == "__main__":
    unittest.main()
