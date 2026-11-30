from __future__ import annotations

import unittest
from datetime import datetime
from datetime import timezone
from unittest.mock import Mock

from strategies.grizzly.strategy import Grizzly


class GrizzlyStartupTests(unittest.TestCase):
    def test_composite_warmup_finishes_before_market_data_subscriptions(self) -> None:
        strategy = Mock()
        strategy.cache.instrument.return_value = object()
        strategy.config.instrument_id = "ETHUSDT-PERP.BINANCE"
        strategy.config.warmup_days = 10
        strategy.clock.utc_now.return_value = datetime(2026, 8, 27, tzinfo=timezone.utc)
        strategy.composite_bar_type = None
        strategy.signal_bar_type = "5m-external"
        strategy.fifteen_bar_type = "15m-internal"
        strategy.fifteen_composite_bar_type = "15m-composite"
        strategy.hourly_bar_type = "1h-internal"
        strategy.hourly_composite_bar_type = "1h-composite"
        strategy.trend_bar_type = "4h-internal"
        strategy.trend_composite_bar_type = "4h-composite"
        strategy.daily_bar_type = "1d-internal"
        strategy.daily_composite_bar_type = "1d-composite"
        strategy._subscribe_bars_after_warmup = Mock()

        Grizzly.on_start(strategy)

        strategy.subscribe_bars.assert_not_called()
        strategy.request_bars.assert_not_called()
        strategy.request_aggregated_bars.assert_called_once_with(
            ["15m-composite", "1h-composite", "4h-composite", "1d-composite"],
            start=datetime(2026, 8, 17, tzinfo=timezone.utc),
            include_external_data=True,
            update_subscriptions=True,
            callback=strategy._subscribe_bars_after_warmup,
        )

    def test_warmup_callback_subscribes_each_bar_type_once(self) -> None:
        strategy = Mock()
        strategy.composite_bar_type = None
        strategy.signal_bar_type = "5m"
        strategy.fifteen_bar_type = "15m"
        strategy.fifteen_composite_bar_type = "15m-composite"
        strategy.hourly_bar_type = "1h"
        strategy.hourly_composite_bar_type = "1h-composite"
        strategy.trend_bar_type = "4h"
        strategy.trend_composite_bar_type = "4h-composite"
        strategy.daily_bar_type = "1d"
        strategy.daily_composite_bar_type = "1d-composite"

        Grizzly._subscribe_bars_after_warmup(strategy, object())

        self.assertEqual(
            [call.args[0] for call in strategy.subscribe_bars.call_args_list],
            ["5m", "15m-composite", "1h-composite", "4h-composite", "1d-composite"],
        )


if __name__ == "__main__":
    unittest.main()
