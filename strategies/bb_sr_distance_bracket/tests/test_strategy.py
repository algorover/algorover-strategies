import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bb_sr_distance_bracket import BbSrDistanceBracket, BbSrDistanceBracketConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(200),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbSrDistanceBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbSrDistanceBracket(config)
        self.assertEqual(strategy.config.bb_length, 20)

    def test_advance_synthetic_bars(self) -> None:
        config = BbSrDistanceBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbSrDistanceBracket(config)
        price = 3000.0
        for i in range(30):
            price += 10.0 if i % 5 else -15.0
            strategy._advance(_bar(price, i), trade=False)

    def test_long_entry_only_needs_valid_support(self) -> None:
        config = BbSrDistanceBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbSrDistanceBracket(config)
        for i in range(25):
            strategy._advance(_bar(3000.0 - i * 50, i), trade=False)
        strategy._valid_support = 2500.0
        strategy._valid_resistance = 0.0
        for i in range(20):
            strategy._closes.append(2800.0 - i * 5)
        long_sig, short_sig = strategy._advance(_bar(2000.0, 99), trade=True)
        self.assertTrue(long_sig)
        self.assertFalse(short_sig)

    def _managed_strategy(self):
        strategy = BbSrDistanceBracket(
            BbSrDistanceBracketConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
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

    def test_managed_sizing_uses_exposure_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_sr_distance_bracket.strategy.sizing_snapshot",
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
                "strategies.bb_sr_distance_bracket.strategy.sizing_snapshot",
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
                "strategies.bb_sr_distance_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_brackets_use_actual_average_fill_and_package_version(self) -> None:
        strategy = self._managed_strategy()
        strategy._stop_price = 1.0
        strategy._take_profit_price = 1.0
        stub = SimpleNamespace(
            config=strategy.config,
            cache=SimpleNamespace(
                positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
            ),
            id="test-strategy",
            _stop_price=1.0,
            _take_profit_price=1.0,
        )
        BbSrDistanceBracket._refresh_brackets_from_position(stub, long=True)
        self.assertAlmostEqual(stub._stop_price, 99.85)
        self.assertAlmostEqual(stub._take_profit_price, 100.30)
        resolved = resolve_strategy(
            "bb_sr_distance_bracket",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbSrDistanceBracket)


if __name__ == "__main__":
    unittest.main()
