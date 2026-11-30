import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.binomial_cdf_ema_long import BinomialCdfEmaLong, BinomialCdfEmaLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BinomialCdfEmaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BinomialCdfEmaLong(config)
        self.assertEqual(strategy.config.cdf_lookback, 20)

    def _managed_strategy(self):
        strategy = BinomialCdfEmaLong(BinomialCdfEmaLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_rejects_existing_and_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.binomial_cdf_ema_long.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.binomial_cdf_ema_long.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_signal_exit_closes_long_reduce_only(self):
        strategy = self._managed_strategy()
        bar_type = strategy.config.bar_type
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("99.00"),
            close=Price.from_str("100.00"),
            volume=Quantity.from_int(1),
            ts_event=1,
            ts_init=1,
        )
        portfolio = SimpleNamespace(is_net_long=lambda _instrument: True)
        with (
            patch.object(strategy, "_update"),
            patch.object(strategy, "_signal_snapshot", return_value=(False, True)),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(BinomialCdfEmaLong, "portfolio", new_callable=PropertyMock, return_value=portfolio),
            patch.object(strategy, "close_all_positions") as close,
        ):
            strategy.on_bar(bar)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)


if __name__ == "__main__":
    unittest.main()
