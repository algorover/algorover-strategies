import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.bb_asymmetric_upper_cross_long import (
    BbAsymmetricUpperCrossLong,
    BbAsymmetricUpperCrossLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbAsymmetricUpperCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = BbAsymmetricUpperCrossLong(config)
        self.assertIsInstance(config, ManagedStrategyConfig)
        self.assertEqual(strategy.config.length, 100)
        self.assertEqual(strategy.config.mult_upper, 3.0)

    def test_advance_synthetic_bars(self) -> None:
        config = BbAsymmetricUpperCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = BbAsymmetricUpperCrossLong(config)
        for i in range(110):
            strategy._advance(100.0 + i * 0.5, trade=False)

    def test_long_exit_closes_reduce_only_position(self) -> None:
        strategy = BbAsymmetricUpperCrossLong(
            BbAsymmetricUpperCrossLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=0.30,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._prev_close = 101.0
        strategy._prev_upper = 100.0
        strategy._prev_lower = 95.0
        strategy._closes.extend([100.0] * 100)
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(94.0, 1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        with self.assertRaises(OrderSizingError) as exceeded:
            capital_fraction_decision(
                initial_capital=100_000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                contract_multiplier=1.0,
                current_equity=100_000.0,
                current_gross_exposure=80_000.0,
                reserved_open_order_exposure=0.0,
            )
        self.assertEqual(exceeded.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")

    def test_entry_sizing_passes_explicit_exposure_and_exits_bypass_it(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("strategy.py").read_text()
        self.assertIn("sizing_snapshot", source)
        self.assertIn("current_gross_exposure=current_gross_exposure", source)
        self.assertNotIn("notional_fraction", source)
        self.assertNotIn("balance_total", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
