import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bbmc_williams_pct_bracket_long import BbmcWilliamsPctBracketLong, BbmcWilliamsPctBracketLongConfig


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class BbmcWilliamsPctBracketLongTests(unittest.TestCase):
    def _managed_strategy(self) -> BbmcWilliamsPctBracketLong:
        config = BbmcWilliamsPctBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BbmcWilliamsPctBracketLong(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_exposure_rejection(self, output: StringIO) -> None:
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret", line.lower())

    def test_config_constructs(self) -> None:
        config = BbmcWilliamsPctBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BbmcWilliamsPctBracketLong(config)
        self.assertEqual(strategy.config.take_profit_pct, 0.33)

    def test_advance_runs_without_exception(self) -> None:
        config = BbmcWilliamsPctBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            baseline_length=8,
            williams_length=5,
            output_ema_length=3,
        )
        strategy = BbmcWilliamsPctBracketLong(config)
        closes = (100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 112.0)
        state = None
        for idx, close in enumerate(closes):
            state = strategy._advance(_bar(close + 1.0, close - 1.0, close, idx + 1), trade=idx == len(closes) - 1)
        self.assertIsNotNone(state)

    def test_existing_position_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbmc_williams_pct_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_exposure_rejection(output)

    def test_reserved_opening_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbmc_williams_pct_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_exposure_rejection(output)

    def test_flat_managed_entry_scales_with_contract_multiplier(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbmc_williams_pct_bracket_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_max_hold_closes_long_position_reduce_only(self) -> None:
        strategy = BbmcWilliamsPctBracketLong(
            BbmcWilliamsPctBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0,
                order_fraction=0.3,
                max_hold_bars=1,
            ),
        )
        strategy.instrument = object()
        strategy._entry_price = 100.0
        strategy._take_profit_price = 200.0
        with (
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy, "_advance", return_value={"stop_price": None, "long_entry": False}),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(
                BbmcWilliamsPctBracketLong,
                "portfolio",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(is_net_long=lambda instrument_id: True),
            ),
        ):
            strategy.on_bar(_bar(101.0, 99.0, 100.0, 1))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
