from __future__ import annotations


def cost_params(mcfg: dict) -> dict:
    c = mcfg["costs"]
    return {"slip": c["slippage_bps"] / 1e4, "stop_slip": c["stop_extra_slippage_bps"] / 1e4,
            "fee_buy": (c["commission_bps"] + c["regulatory_buy_bps"]) / 1e4,
            "fee_sell": (c["commission_bps"] + c["regulatory_sell_bps"]) / 1e4, "tax": c["tax_rate"]}


def net_return(entry, exitp, cp: dict, after_tax: bool = True):
    """Net return of a round trip. Slippage is already inside entry/exit prices; fees applied here; tax on gains only
    (no loss offsets — conservative)."""
    r = exitp * (1 - cp["fee_sell"]) / (entry * (1 + cp["fee_buy"])) - 1
    if after_tax and cp["tax"]:
        r = r - cp["tax"] * r.clip(lower=0) if hasattr(r, "clip") else r - cp["tax"] * max(r, 0)
    return r
