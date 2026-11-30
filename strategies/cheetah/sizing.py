"""Managed budget and exchange-unit boundary for every opening submission."""
from decimal import Decimal, ROUND_FLOOR

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


def opening_quantity(owner, price, requested=None):
    cfg, instrument = owner.config, owner.instrument
    try:
        # The strategy requires an exclusive account. Include any unexpected
        # same-venue position too; the Runtime still owns the final hard gate.
        ids = {cfg.instrument_id}
        ids.update(p.instrument_id for p in owner.cache.positions_open()
                   if p.instrument_id.venue == cfg.instrument_id.venue)
        snapshot = account_exposure_snapshot(owner.portfolio, owner.cache, ids)
        if snapshot.current_equity < cfg.minimum_account_balance:
            return None
        multiplier = float(instrument.multiplier)
        scale = 1.0
        if requested is not None:
            scale = requested.as_double() * price * multiplier / (
                cfg.initial_capital * cfg.leverage * cfg.order_fraction)
        decision = capital_fraction_decision(
            initial_capital=cfg.initial_capital, leverage=cfg.leverage,
            order_fraction=cfg.order_fraction,
            max_total_exposure_fraction=cfg.max_total_exposure_fraction,
            max_equivalent_leverage=cfg.max_equivalent_leverage,
            current_equity=snapshot.current_equity,
            current_gross_exposure=snapshot.current_gross_exposure,
            reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
            price=price, contract_multiplier=multiplier,
            strategy_size_multiplier=scale,
        )
        def floor_quantity(raw):
            step = Decimal(str(instrument.size_increment))
            if not step.is_finite() or step <= 0:
                raise ValueError("invalid size increment")
            value = Decimal(str(raw))
            if instrument.max_quantity is not None:
                value = min(value, instrument.max_quantity.as_decimal())
            value = (value / step).to_integral_value(rounding=ROUND_FLOOR) * step
            return instrument.make_qty(value, round_down=True)
        quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=floor_quantity)
        minimums = validate_order_minimums(
            quantity=quantity.as_double(), price=price, contract_multiplier=multiplier,
            min_quantity=None if instrument.min_quantity is None else instrument.min_quantity.as_double(),
            min_notional=None if instrument.min_notional is None else instrument.min_notional.as_double(),
        )
    except OrderSizingError as error:
        emit_order_sizing_rejection(strategy_slug='cheetah', instrument_id=str(cfg.instrument_id), error=error)
        return None
    emit_order_sizing_approved(strategy_slug='cheetah', instrument_id=str(cfg.instrument_id), context={
        'initial_capital':cfg.initial_capital, 'leverage':cfg.leverage,
        'order_fraction':cfg.order_fraction, 'target_notional':decision.target_notional,
        'quantity':quantity.as_double(), 'actual_notional':minimums.actual_notional,
        'current_equity':snapshot.current_equity, 'current_gross_exposure':snapshot.current_gross_exposure,
        'reserved_open_order_exposure':snapshot.reserved_open_order_exposure,
        'contract_multiplier':multiplier,
    })
    return quantity
