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

from strategies.adaptive_cmo_mean_reversion import (
    AdaptiveCmoMeanReversion,
    AdaptiveCmoMeanReversionConfig,
)
from strategies.adaptive_cmo_mean_reversion.strategy import (
    bars_since_condition,
    chande_momentum_oscillator,
)


def _bar(bar_type: BarType, close: float, open_: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 10:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class AdaptiveCmoMeanReversionTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = AdaptiveCmoMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            cmo_period=9,
            buy_threshold=-50.0,
            sell_threshold=50.0,
            max_bars_since_buy=5,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = AdaptiveCmoMeanReversion(config)
        self.assertEqual(config.cmo_period, 9)
        self.assertEqual(config.max_bars_since_buy, 5)
        self.assertFalse(strategy._in_trade)

    def test_cmo_uses_gains_and_losses_from_complete_window(self) -> None:
        self.assertAlmostEqual(
            chande_momentum_oscillator((-3.0, -2.0, 1.0, -4.0)),
            -80.0,
        )
        self.assertEqual(chande_momentum_oscillator((1.0, 2.0, 3.0)), 100.0)
        self.assertIsNone(chande_momentum_oscillator((0.0, 0.0)))

    def test_bars_since_buy_resets_on_repeated_buy_signal(self) -> None:
        state = None
        observed = []
        for condition in (False, True, False, False, True, False, False, False, False, False):
            state = bars_since_condition(state, condition)
            observed.append(state)
        self.assertEqual(observed, [None, 0, 1, 2, 0, 1, 2, 3, 4, 5])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = AdaptiveCmoMeanReversionConfig(**values)
        strategy = AdaptiveCmoMeanReversion(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertIsInstance(strategy, AdaptiveCmoMeanReversion)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveCmoMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveCmoMeanReversion(config)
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
        config = AdaptiveCmoMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveCmoMeanReversion(config)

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
        config = AdaptiveCmoMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveCmoMeanReversion(config)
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

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        strategy = AdaptiveCmoMeanReversion(
            AdaptiveCmoMeanReversionConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._entry_price = 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(bar_type, 94.0, 94.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_sizing_rejection_does_not_lock_in_trade(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        strategy = AdaptiveCmoMeanReversion(
            AdaptiveCmoMeanReversionConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000,
                order_fraction=0.30,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (True, False)
        strategy._qty = lambda price: None
        strategy._in_trade = False
        strategy.submit_order = lambda order: self.fail("rejected sizing must not submit")
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: False,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(bar_type, 100.0, 100.0, 0))
        self.assertFalse(strategy._in_trade)


if __name__ == "__main__":
    unittest.main()
