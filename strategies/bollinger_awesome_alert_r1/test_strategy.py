import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bollinger_awesome_alert_r1.strategy import BollingerAwesomeAlertR1StrategyConfig
from strategies.bollinger_awesome_alert_r1.strategy import _BollingerAwesomeSignalState
from strategies.bollinger_awesome_alert_r1.strategy import _PineEma


class BollingerAwesomeAlertR1StrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )

    def test_default_config_preserves_source_inputs(self) -> None:
        config = BollingerAwesomeAlertR1StrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.95,
            max_total_exposure_fraction=0.95, max_equivalent_leverage=1.0,
        )

        self.assertFalse(config.bb_use_ema)
        self.assertFalse(config.bb_filter)
        self.assertFalse(config.sqz_filter)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_source, "close")
        self.assertEqual(config.bb_mult, 2.0)
        self.assertEqual(config.fast_ma_len, 3)
        self.assertEqual(config.awesome_slow, 34)
        self.assertEqual(config.awesome_fast, 5)
        self.assertEqual(config.sqz_length, 100)
        self.assertEqual(config.sqz_threshold, 50.0)

    def test_ema_uses_sma_seed(self) -> None:
        ema = _PineEma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_rising_awesome_confirms_upward_midline_cross(self) -> None:
        state = self._state()
        for close in (10.0, 10.0, 9.0, 8.0, 8.0):
            state.update(close, close, close, close)

        signal = state.update(12.0, 12.0, 12.0, 12.0)

        self.assertTrue(signal.long)
        self.assertFalse(signal.short)

    def test_non_rising_awesome_confirms_downward_midline_cross(self) -> None:
        state = self._state()
        for close in (10.0, 10.0, 11.0, 12.0, 12.0):
            state.update(close, close, close, close)

        signal = state.update(8.0, 8.0, 8.0, 8.0)

        self.assertFalse(signal.long)
        self.assertTrue(signal.short)

    def test_band_filter_rejects_close_outside_upper_band(self) -> None:
        state = self._state(bb_filter=True, bb_mult=0.5)
        for close in (10.0, 10.0, 9.0, 8.0, 8.0):
            state.update(close, close, close, close)

        signal = state.update(20.0, 20.0, 20.0, 20.0)

        self.assertFalse(signal.long)
        self.assertFalse(signal.short)

    def test_selected_price_source_is_used_for_cross_but_close_confirmation_remains(self) -> None:
        state = self._state(bb_source="open")
        for value in (10.0, 10.0, 9.0, 8.0, 8.0):
            state.update(value, value, value, value)

        signal = state.update(12.0, 20.0, 5.0, 12.0)

        self.assertTrue(signal.long)

    def test_managed_quantity_counts_filled_and_reserved_exposure(self) -> None:
        from strategies.bollinger_awesome_alert_r1.strategy import BollingerAwesomeAlertR1Strategy

        strategy = BollingerAwesomeAlertR1Strategy(
            BollingerAwesomeAlertR1StrategyConfig(
                instrument_id=self.instrument_id, bar_type=self.bar_type,
                initial_capital=100.0, leverage=1.0, order_fraction=0.95,
                max_total_exposure_fraction=0.95, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_awesome_alert_r1.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 4.75)
        for snapshot in ((100.0, 96.0, 0.0), (100.0, 0.0, 96.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_awesome_alert_r1.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    @staticmethod
    def _state(**overrides) -> _BollingerAwesomeSignalState:
        parameters = {
            "bb_use_ema": False,
            "bb_filter": False,
            "sqz_filter": False,
            "bb_length": 3,
            "bb_source": "close",
            "bb_mult": 2.0,
            "fast_ma_len": 2,
            "awesome_slow": 3,
            "awesome_fast": 1,
            "sqz_length": 3,
            "sqz_threshold": 50.0,
        }
        parameters.update(overrides)
        return _BollingerAwesomeSignalState(**parameters)


if __name__ == "__main__":
    unittest.main()
