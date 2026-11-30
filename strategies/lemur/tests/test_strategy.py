from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus
from nautilus_trader.common.component import TestClock
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.portfolio.portfolio import Portfolio
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs

from strategies.lemur.strategy import Lemur
from strategies.lemur.strategy import LemurConfig


INSTRUMENT_ID = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
HOUR_BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
MINUTE_BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
TEST_INSTRUMENT = TestInstrumentProvider.ethusdt_perp_binance()


def _make_config(**overrides) -> LemurConfig:
    values = {
        "instrument_id": INSTRUMENT_ID,
        "bar_type": HOUR_BAR_TYPE,
    }
    values.update(overrides)
    return LemurConfig(**values)


def _wired_strategy(config: LemurConfig | None = None) -> Lemur:
    clock = TestClock()
    msgbus = MessageBus(trader_id=TestIdStubs.trader_id(), clock=clock)
    cache = Cache(database=None)
    cache.add_instrument(TEST_INSTRUMENT)
    portfolio = Portfolio(msgbus=msgbus, cache=cache, clock=clock)
    strategy = Lemur(config or _make_config())
    strategy.register(
        trader_id=TestIdStubs.trader_id(),
        portfolio=portfolio,
        msgbus=msgbus,
        cache=cache,
        clock=clock,
    )
    strategy.request_bars = MagicMock()
    strategy.request_aggregated_bars = MagicMock()
    strategy.subscribe_bars = MagicMock()
    return strategy


class LemurWarmupTests(unittest.TestCase):
    def test_default_warmup_sends_one_aggregated_request_and_defers_subscribe(self) -> None:
        strategy = _wired_strategy()
        strategy.on_start()

        strategy.request_bars.assert_not_called()
        strategy.subscribe_bars.assert_not_called()
        strategy.request_aggregated_bars.assert_called_once()

        args, kwargs = strategy.request_aggregated_bars.call_args
        self.assertEqual(
            list(args[0]),
            [strategy.trend_composite_bar_type, strategy.daily_composite_bar_type],
        )
        self.assertTrue(kwargs["include_external_data"])
        self.assertTrue(kwargs["update_subscriptions"])
        self.assertEqual(kwargs["callback"], strategy._on_warmup_complete)

        kwargs["callback"]("request-id")
        strategy.subscribe_bars.assert_any_call(strategy.signal_bar_type)
        strategy.subscribe_bars.assert_any_call(strategy.trend_composite_bar_type)
        strategy.subscribe_bars.assert_any_call(strategy.daily_composite_bar_type)
        self.assertEqual(strategy.subscribe_bars.call_count, 3)

    def test_native_only_warmup_requests_source_bars_and_subscribes_immediately(self) -> None:
        strategy = _wired_strategy(
            _make_config(
                signal_bar_spec="1-HOUR-LAST-INTERNAL",
                trend_bar_spec="1-HOUR-LAST-INTERNAL",
                daily_bar_spec="1-HOUR-LAST-INTERNAL",
            ),
        )
        strategy.on_start()

        strategy.request_aggregated_bars.assert_not_called()
        strategy.request_bars.assert_called_once()
        self.assertEqual(strategy.request_bars.call_args.args[0], strategy.signal_bar_type)
        strategy.subscribe_bars.assert_called_once_with(strategy.signal_bar_type)

    def test_all_composite_warmup_does_not_request_source_bars_twice(self) -> None:
        strategy = _wired_strategy(_make_config(bar_type=MINUTE_BAR_TYPE))
        strategy.on_start()

        strategy.request_bars.assert_not_called()
        strategy.subscribe_bars.assert_not_called()
        args, kwargs = strategy.request_aggregated_bars.call_args
        self.assertEqual(
            list(args[0]),
            [
                strategy.composite_bar_type,
                strategy.trend_composite_bar_type,
                strategy.daily_composite_bar_type,
            ],
        )
        self.assertTrue(kwargs["include_external_data"])
        self.assertEqual(kwargs["callback"], strategy._on_warmup_complete)
