from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.apz_band_stance_flip import ApzBandStanceFlip, ApzBandStanceFlipConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 60_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=price,
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ApzBandStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = ApzBandStanceFlip(config)
        self.assertEqual(strategy.config.n_periods, 20)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)
        self.assertEqual(strategy.config.max_hold_bars, 240)

    def test_advance_numeric_path(self) -> None:
        config = ApzBandStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            n_periods=9,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = ApzBandStanceFlip(config)
        close = 100.0
        for index in range(30):
            close += 0.5
            strategy._advance(_make_bar(close, index=index), trade=False)
        self.assertIsNotNone(strategy._val1_outer)
        self.assertIsNotNone(strategy._val2_outer)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = ApzBandStanceFlip(
            ApzBandStanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: 1
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
