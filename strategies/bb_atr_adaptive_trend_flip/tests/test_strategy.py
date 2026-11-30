import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.bb_atr_adaptive_trend_flip import (
    BbAtrAdaptiveTrendFlip,
    BbAtrAdaptiveTrendFlipConfig,
)
from strategies.bb_atr_adaptive_trend_flip.strategy import _AdaptiveTrendEngine


class BbAtrAdaptiveTrendFlipTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbAtrAdaptiveTrendFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = BbAtrAdaptiveTrendFlip(config)
        self.assertIsInstance(config, ManagedStrategyConfig)
        self.assertEqual(strategy.config.bandwidth, 50.0)

    def test_engine_numeric_path(self) -> None:
        engine = _AdaptiveTrendEngine(atr_period=2, bandwidth=50.0, min_factor=0.5, max_factor=3.0)
        close = 100.0
        for index in range(40):
            close += 0.3 if index % 4 else -0.1
            result = engine.update(
                open_=close - 0.05,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
            )
            if result is not None:
                self.assertIn("long", result)
                break
        else:
            self.fail("expected engine to initialize")

    def test_loss_cut_closes_reduce_only_position(self) -> None:
        strategy = BbAtrAdaptiveTrendFlip(
            BbAtrAdaptiveTrendFlipConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=0.30,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: {
            "long": False,
            "short": False,
            "close_long": True,
            "close_short": False,
        }
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(
                Bar(
                    bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                    open=Price.from_str("100.00"),
                    high=Price.from_str("101.00"),
                    low=Price.from_str("99.00"),
                    close=Price.from_str("100.00"),
                    volume=Quantity.from_str("1"),
                    ts_event=1,
                    ts_init=1,
                ),
            )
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
        self.assertIn("close_all_positions(trade_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
