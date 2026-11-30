"""V4.1 EX-11: the Runtime's INTERNAL minute bar on venues that stream no candles is the same contract.

EP-503 fixed netting_grid_test and netting_dca_test; this strategy kept the EXTERNAL-only check and
failed with ONE_MINUTE_BAR_REQUIRED on Upbit.
"""
import unittest
from types import SimpleNamespace

from ..strategy import NettingTestExecution

INSTRUMENT = 'BTC-USDT.UPBIT'


def _check(bar_type, *, instrument=INSTRUMENT, interval=60):
    owner = SimpleNamespace(
        config=SimpleNamespace(instrument_id=instrument, bar_type=bar_type, decision_interval_seconds=interval,
                               max_bar_age_seconds=90, order_timeout_seconds=60, bar_timestamp_mode='AUTO'),
        instrument_id=instrument,
    )
    NettingTestExecution.validate_market_config(owner)


class MarketConfigTests(unittest.TestCase):
    def test_external_and_runtime_internal_minute_bars_are_accepted(self):
        for source in ('EXTERNAL', 'INTERNAL'):
            with self.subTest(source=source):
                _check(f'{INSTRUMENT}-1-MINUTE-LAST-{source}')

    def test_other_periods_prices_instruments_and_intervals_stay_refused(self):
        for bar_type, changes in (
            (f'{INSTRUMENT}-5-MINUTE-LAST-INTERNAL', {}),
            (f'{INSTRUMENT}-1-MINUTE-MID-INTERNAL', {}),
            ('ETH-USDT.UPBIT-1-MINUTE-LAST-INTERNAL', {}),
            (f'{INSTRUMENT}-1-MINUTE-LAST-INTERNAL', {'interval': 61}),
        ):
            with self.subTest(bar_type=bar_type, changes=changes):
                with self.assertRaisesRegex(ValueError, 'ONE_MINUTE_BAR_REQUIRED'):
                    _check(bar_type, **changes)


if __name__ == '__main__':
    unittest.main()
