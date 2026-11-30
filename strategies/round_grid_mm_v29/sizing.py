"""Admission for non-reduce-only TP submissions and quantity increases."""
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def approve_tp(owner, quantity, price, exclude=None):
    cfg = owner.config
    try:
        snapshot = account_exposure_snapshot(
            owner.portfolio, owner.cache, [cfg.instrument_id],
            exclude_order_ids=() if exclude is None else (str(exclude),),
        )
        notional = quantity.as_double() * price.as_double() * float(owner.instrument.multiplier)
        decision = capital_fraction_decision(
            initial_capital=cfg.initial_capital, leverage=cfg.leverage,
            order_fraction=cfg.order_fraction,
            max_total_exposure_fraction=cfg.max_total_exposure_fraction,
            max_equivalent_leverage=cfg.max_equivalent_leverage,
            current_equity=snapshot.current_equity,
            current_gross_exposure=snapshot.current_gross_exposure,
            reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
            price=price.as_double(), contract_multiplier=float(owner.instrument.multiplier),
            strategy_size_multiplier=notional / (cfg.initial_capital * cfg.leverage * cfg.order_fraction),
        )
    except OrderSizingError as error:
        emit_order_sizing_rejection(strategy_slug='round-grid-mm-v29', instrument_id=str(cfg.instrument_id),error=error)
        return False
    emit_order_sizing_approved(strategy_slug='round-grid-mm-v29', instrument_id=str(cfg.instrument_id),context={
        'initial_capital':cfg.initial_capital, 'leverage':cfg.leverage, 'order_fraction':cfg.order_fraction,
        'target_notional':decision.target_notional, 'quantity':quantity.as_double(),
        'actual_notional':notional, 'current_equity':snapshot.current_equity,
        'current_gross_exposure':snapshot.current_gross_exposure,
        'reserved_open_order_exposure':snapshot.reserved_open_order_exposure,
    })
    return True
