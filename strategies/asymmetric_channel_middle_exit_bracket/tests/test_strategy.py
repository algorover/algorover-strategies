import json
import unittest
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import decode_runtime_event
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection

from strategies.asymmetric_channel_middle_exit_bracket import (
    AsymmetricChannelMiddleExitBracket,
    AsymmetricChannelMiddleExitBracketConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0"),
        ts_event=ts,
        ts_init=ts,
    )


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return _bar(high if high is not None else close, low if low is not None else close, close, ts)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AsymmetricChannelMiddleExitBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.3,
        )
        self.assertEqual(config.buy_channel_period, 13)
        self.assertEqual(config.stop_loss_pct, 9.0)
        self.assertEqual(config.take_profit_pct, 46.0)

    def test_advance_synthetic_bars(self):
        strategy = AsymmetricChannelMiddleExitBracket(
            AsymmetricChannelMiddleExitBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.3,
            ),
        )
        price = 50000.0
        for i in range(25):
            close = price + i * 10.0
            h = close + 100.0
            l = close - 100.0
            strategy._advance(_bar(h, l, close, i + 1), trade=False)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_config = AsymmetricChannelMiddleExitBracketConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(strategy_config.order_fraction, 0.3)
        self.assertEqual(strategy_config.max_equivalent_leverage, 10.0)
        self.assertNotIn("notional_fraction", defaults["strategy"])

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AsymmetricChannelMiddleExitBracket(
            AsymmetricChannelMiddleExitBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                take_profit_pct=46.0,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False, None, None)
        strategy._entry_price = 100.0
        strategy._stop_price = 95.0
        strategy._take_profit_price = 146.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1, high=94.0, low=94.0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
        )
        with self.assertRaises(OrderSizingError) as exceeded:
            capital_fraction_decision(
                current_gross_exposure=80_000.0,
                reserved_open_order_exposure=0.0,
                **kwargs,
            )
        self.assertEqual(exceeded.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")
        with self.assertRaises(OrderSizingError) as reserved:
            capital_fraction_decision(
                current_gross_exposure=0.0,
                reserved_open_order_exposure=80_000.0,
                **kwargs,
            )
        self.assertEqual(reserved.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")

    def test_leverage_scales_target_notional_linearly(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        levered = capital_fraction_decision(
            initial_capital=100_000.0,
            leverage=2.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertAlmostEqual(levered.target_notional, base.target_notional * 2.0)

    def test_minimum_order_rejection_uses_shared_envelope(self) -> None:
        with self.assertRaises(OrderSizingError) as ctx:
            validate_order_minimums(
                quantity=0.001,
                price=100.0,
                contract_multiplier=1.0,
                min_quantity=1.0,
            )
        self.assertEqual(ctx.exception.code.canonical_code, "order_size_below_minimum")
        stream = StringIO()
        emit_order_sizing_rejection(
            strategy_slug="asymmetric-channel-middle-exit-bracket",
            error=ctx.exception,
            instrument_id="BTCUSDT-PERP.BINANCE",
            stream=stream,
        )
        payload = decode_runtime_event(stream.getvalue().strip())
        error = payload["error"]
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(error["code"], "order_size_below_minimum")
        self.assertEqual(error["effect"], "known_no_effect")
        self.assertFalse(error["retry_safe"])
        self.assertEqual(error["recovery"], "correct_input")

    def test_entry_sizing_passes_explicit_exposure_and_exits_bypass_it(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("strategy.py").read_text()
        self.assertIn("sizing_snapshot", source)
        self.assertIn("current_gross_exposure=current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure=reserved_open_order_exposure", source)
        self.assertNotIn("current_gross_exposure=0", source)
        self.assertNotIn("notional_fraction", source)
        self.assertNotIn("balance_total", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
