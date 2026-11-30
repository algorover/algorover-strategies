import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.bb_asymmetric_dual_bracket_flip import (
    BbAsymmetricDualBracketFlip,
    BbAsymmetricDualBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{(high if high is not None else close):.2f}"),
        low=Price.from_str(f"{(low if low is not None else close):.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbAsymmetricDualBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = BbAsymmetricDualBracketFlip(config)
        self.assertIsInstance(config, ManagedStrategyConfig)
        self.assertEqual(strategy.config.long_bb_length, 25)

    def test_advance_warmup_path(self) -> None:
        config = BbAsymmetricDualBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = BbAsymmetricDualBracketFlip(config)
        closes = [100.0 + i * 0.5 for i in range(45)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(_make_bar(close, index=index), trade=False)
        result = strategy._advance(_make_bar(closes[-1], index=46), trade=True)
        self.assertIsNotNone(result)

    def test_close_position_reduce_only_uses_position_qty(self) -> None:
        strategy = BbAsymmetricDualBracketFlip(
            BbAsymmetricDualBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
            ),
        )
        strategy.instrument = SimpleNamespace(
            make_qty=lambda qty, round_down=True: Quantity.from_str(f"{qty:.3f}"),
        )
        position = SimpleNamespace(quantity=Quantity.from_str("2.500"), is_long=True, is_short=False)
        cache = SimpleNamespace(positions_open=lambda **kwargs: [position])
        submitted: list[dict[str, object]] = []
        strategy.submit_order = lambda order: submitted.append(
            {
                "reduce_only": order.is_reduce_only,
                "quantity": float(order.quantity),
                "side": order.side,
            },
        )
        order_factory = SimpleNamespace(
            market=lambda **kwargs: SimpleNamespace(
                is_reduce_only=kwargs.get("reduce_only", False),
                quantity=kwargs["quantity"],
                side=kwargs["order_side"],
            ),
        )
        with (
            patch.object(type(strategy), "cache", new_callable=PropertyMock) as mocked_cache,
            patch.object(type(strategy), "order_factory", new_callable=PropertyMock) as mocked_factory,
        ):
            mocked_cache.return_value = cache
            mocked_factory.return_value = order_factory
            strategy._close_position_reduce_only()
        self.assertEqual(len(submitted), 1)
        self.assertTrue(submitted[0]["reduce_only"])
        self.assertEqual(submitted[0]["quantity"], 2.5)
        self.assertEqual(submitted[0]["side"], OrderSide.SELL)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        with self.assertRaises(OrderSizingError) as reserved:
            capital_fraction_decision(
                initial_capital=100_000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                contract_multiplier=1.0,
                current_equity=100_000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=80_000.0,
            )
        self.assertEqual(reserved.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")

    def test_entry_sizing_passes_explicit_exposure_and_exits_bypass_it(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("strategy.py").read_text()
        self.assertIn("sizing_snapshot", source)
        self.assertIn("_close_position_reduce_only", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("position.quantity", source)
        self.assertNotIn("notional_fraction", source)
        self.assertNotIn("balance_total", source)


if __name__ == "__main__":
    unittest.main()
