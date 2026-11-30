import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
import strategies.adaptive_ema_rsi_atr as package
from strategies.adaptive_ema_rsi_atr import AdaptiveEmaRsiAtr, AdaptiveEmaRsiAtrConfig
from strategies.adaptive_ema_rsi_atr.strategy import (
    _PineAtr,
    _PineRsi,
    bracket_prices,
    crossover,
    crossunder,
)


def _bar(bar_type: BarType, close: float, open_: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_package_exports_and_discovery(self) -> None:
        self.assertEqual(
            package.__all__,
            ["AdaptiveEmaRsiAtr", "AdaptiveEmaRsiAtrConfig"],
        )
        self.assertIsNotNone(
            resolve_strategy(
                "adaptive_ema_rsi_atr",
                strategies_root=Path(__file__).parents[2],
            )
        )

    def test_source_defaults_construct_explicitly(self) -> None:
        config = AdaptiveEmaRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            atr_length=14,
            atr_multiplier=2.5,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            initial_capital=100_000,
            leverage=1.0,
            order_fraction=1.0,
            warmup_days=3,
        )
        strategy = AdaptiveEmaRsiAtr(config)
        self.assertEqual(int(strategy.config.fast_length), 9)
        self.assertEqual(float(strategy.config.atr_multiplier), 2.5)
        self.assertEqual(int(strategy.config.max_hold_bars), 168)
        self.assertEqual(float(strategy.config.order_fraction), 1.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        self.assertNotIn("notional_fraction", values)
        config = AdaptiveEmaRsiAtrConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertEqual(config.warmup_days, 3)
        self.assertEqual(config.slow_length, 162)
        self.assertEqual(float(config.order_fraction), 0.95)
        self.assertEqual(float(config.initial_capital), 100_000)
        self.assertEqual(float(config.leverage), 1.0)
        self.assertEqual(int(config.max_hold_bars), 168)

    def test_cross_helpers_preserve_strict_current_side(self) -> None:
        self.assertTrue(crossover(2.0, 2.0, 2.1, 2.0))
        self.assertFalse(crossover(1.9, 2.0, 2.0, 2.0))
        self.assertTrue(crossunder(2.0, 2.0, 1.9, 2.0))
        self.assertFalse(crossunder(2.1, 2.0, 2.0, 2.0))

    def test_rsi_uses_wilder_seed_and_extremes(self) -> None:
        rising = _PineRsi(3)
        values = [rising.update(value) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(values, [None, None, None, 100.0])
        falling = _PineRsi(3)
        values = [falling.update(value) for value in (4.0, 3.0, 2.0, 1.0)]
        self.assertEqual(values, [None, None, None, 0.0])

    def test_atr_and_brackets_match_source_formulas(self) -> None:
        atr = _PineAtr(2)
        self.assertIsNone(atr.update(12.0, 8.0, 10.0))
        self.assertEqual(atr.update(15.0, 9.0, 14.0), 5.0)
        self.assertEqual(bracket_prices(100.0, 4.0, 2.5, long=True), (90.0, 120.0))
        self.assertEqual(bracket_prices(100.0, 4.0, 2.5, long=False), (110.0, 80.0))

    def test_invalid_parameter_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_length"):
            AdaptiveEmaRsiAtr(
                AdaptiveEmaRsiAtrConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
                    ),
                    initial_capital=100_000,
                    order_fraction=1.0,
                    fast_length=21,
                    slow_length=9,
                )
            )

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveEmaRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveEmaRsiAtr(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._qty(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)

    def test_rounding_failure_preserves_order_quantity_invalid_event(self) -> None:
        config = AdaptiveEmaRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveEmaRsiAtr(config)

        def reject_rounding(raw, round_down):
            raise ValueError("secret-looking arbitrary instrument error")

        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=reject_rounding,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))

        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret-looking", output.getvalue())

    def test_exposure_limit_emits_order_sizing_exposure_limit_exceeded(self) -> None:
        config = AdaptiveEmaRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveEmaRsiAtr(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = AdaptiveEmaRsiAtr(
            AdaptiveEmaRsiAtrConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000,
                order_fraction=1.0,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        advanced: list[object] = []
        strategy._advance = lambda bar: advanced.append(bar) or None
        strategy._stop_price = 50.0
        strategy._take_profit_price = 200.0
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs)
        )
        portfolio = SimpleNamespace(net_position=lambda _instrument_id: 1.0)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(bar_type, 100.0, 100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(len(advanced), 1)
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._stop_price, 0.0)
        self.assertEqual(strategy._take_profit_price, 0.0)


if __name__ == "__main__":
    unittest.main()
