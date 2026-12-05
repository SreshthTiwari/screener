"""Configuration-driven rule engine.

A strategy spec is plain data:
  params      default parameter values (referenced from rules as "$name"; overridable by UI/optimizer)
  conditions  {name: [rule, ...]}   named AND-groups of rules
  states      [{name, all:[item..]} | {name, any:[[item..],[item..]]}]   highest priority first
  rule        {lhs: fref, op, rhs: number | "$param" | [lo, hi] | fref, label}
  fref        {"f": feature, "args": {...}, "lag": k, "scale": s}      (lag k => value as of t-k)
  item        {"rule": rule} | {"cond": name, "lag": k, "within": w}   (cond true at any of t-k-w+1 .. t-k)
Adding a strategy = adding a spec; no engine change is needed."""
from __future__ import annotations
import json
from typing import Any
import numpy as np, pandas as pd

from ..indicators.panel import Panel


def F(name: str, lag: int = 0, scale: float | str = 1.0, **args) -> dict:
    return {"f": name, "args": args, "lag": lag, "scale": scale}


def R(lhs: dict, op: str, rhs: Any, label: str) -> dict:
    return {"lhs": lhs, "op": op, "rhs": rhs, "label": label}


def COND(name: str, lag: int = 0, within: int = 1) -> dict:
    return {"cond": name, "lag": lag, "within": within}


def RULE(rule: dict) -> dict:
    return {"rule": rule}


class Strategy:
    def __init__(self, spec: dict, params: dict | None = None):
        self.spec = spec
        self.id = spec["id"]
        self.params = {**spec["params"], **(params or {})}
        self.state_names = [s["name"] for s in spec["states"]]
        from collections import OrderedDict
        self._cache: OrderedDict = OrderedDict()
        self._cond: dict = {}
        self.max_rules = 110
        self._pid = None

    # ------------------------------------------------------------ resolution helpers
    def _res(self, v):
        if isinstance(v, str) and v.startswith("$"):
            return self.params[v[1:]]
        if isinstance(v, str) and v.startswith("-$"):
            return -self.params[v[2:]]
        if isinstance(v, (list, tuple)):
            return [self._res(x) for x in v]
        return v

    def _fframe(self, p: Panel, ref: dict) -> pd.DataFrame:
        args = {k: self._res(v) for k, v in ref.get("args", {}).items()}
        df = p.get(ref["f"], **args)
        lag = int(self._res(ref.get("lag", 0)))
        if lag:
            df = df.shift(lag)
        sc = self._res(ref.get("scale", 1.0))
        return df * sc if sc != 1.0 else df

    def _tree(self, o):
        if isinstance(o, dict):
            return {k: self._tree(v) for k, v in o.items() if k != "label"}
        if isinstance(o, (list, tuple)):
            return [self._tree(v) for v in o]
        return self._res(o)

    def rule_frame(self, p: Panel, rule: dict) -> pd.DataFrame:
        if self._pid != id(p):
            self._cache, self._cond, self._pid = type(self._cache)(), {}, id(p)
        key = json.dumps(self._tree(rule), sort_keys=True, default=str)   # resolved => reused across param trials
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        lhs = self._fframe(p, rule["lhs"])
        op, rhs = rule["op"], self._res(rule["rhs"])
        if isinstance(rhs, dict):
            rhs = self._fframe(p, rhs)
        if op == "between":
            out = (lhs >= rhs[0]) & (lhs <= rhs[1])
        elif op == ">":
            out = lhs > rhs
        elif op == ">=":
            out = lhs >= rhs
        elif op == "<":
            out = lhs < rhs
        elif op == "<=":
            out = lhs <= rhs
        else:
            raise ValueError(op)
        out = out.fillna(False) if isinstance(out, pd.DataFrame) else out
        self._cache[key] = out
        if len(self._cache) > self.max_rules:
            self._cache.popitem(last=False)
        return out

    def cond_frame(self, p: Panel, name: str) -> pd.DataFrame:
        if name in self._cond and self._pid == id(p):
            return self._cond[name]
        rules = self.spec["conditions"][name]
        out = None
        for r in rules:
            f = self.rule_frame(p, r)
            out = f if out is None else (out & f)
        self._cond[name] = out
        return out

    def item_frame(self, p: Panel, item: dict) -> pd.DataFrame:
        if "rule" in item:
            return self.rule_frame(p, item["rule"])
        base = self.cond_frame(p, item["cond"])
        lag, w = int(self._res(item.get("lag", 0))), int(self._res(item.get("within", 1)))
        x = base.astype(np.float32)
        if lag:
            x = x.shift(lag)
        if w > 1:
            x = x.rolling(w, min_periods=1).max()
        return x.fillna(0) > 0

    # ------------------------------------------------------------ evaluation
    def evaluate(self, p: Panel, elig: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return int8 frame of state codes: 0 = no signal, k = k-th state in spec order (1 = highest priority)."""
        if self._pid != id(p):
            self._cache, self._cond, self._pid = type(self._cache)(), {}, id(p)
        self._cond = {}                      # params may have changed since the last call
        codes = np.zeros((p.T, p.N), dtype=np.int8)
        for k, st in enumerate(self.spec["states"], start=1):
            groups = st["any"] if "any" in st else [st["all"]]
            ok = None
            for g in groups:
                gm = None
                for it in g:
                    f = self.item_frame(p, it).to_numpy()
                    gm = f if gm is None else (gm & f)
                ok = gm if ok is None else (ok | gm)
            if elig is not None:
                ok = ok & elig.to_numpy()
            codes = np.where((codes == 0) & ok, np.int8(k), codes)
        return pd.DataFrame(codes, index=p.dates, columns=p.tickers)

    # ------------------------------------------------------------ explanations (single cell)
    def _cell(self, p: Panel, ref: dict, t: int, j: int):
        args = {k: self._res(v) for k, v in ref.get("args", {}).items()}
        lag = int(self._res(ref.get("lag", 0)))
        if t - lag < 0:
            return np.nan
        v = p.get(ref["f"], **args).iat[t - lag, j]
        sc = self._res(ref.get("scale", 1.0))
        return float(v) * sc if v == v else np.nan

    def explain_rule(self, p, rule, t, j) -> dict:
        lhs = self._cell(p, rule["lhs"], t, j)
        rhs = self._res(rule["rhs"])
        if isinstance(rhs, dict):
            rhs = self._cell(p, rhs, t, j)
        op = rule["op"]
        if lhs != lhs:
            ok = False
        elif op == "between": ok = rhs[0] <= lhs <= rhs[1]
        elif op == ">": ok = lhs > rhs
        elif op == ">=": ok = lhs >= rhs
        elif op == "<": ok = lhs < rhs
        else: ok = lhs <= rhs
        try:
            label = rule["label"].format(**self.params)
        except Exception:
            label = rule["label"]
        return {"label": label, "value": None if lhs != lhs else lhs, "op": op, "threshold": rhs,
                "lag": int(self._res(rule["lhs"].get("lag", 0))), "pass": bool(ok)}

    def explain(self, p: Panel, t: int, j: int) -> dict:
        conds = {}
        for name, rules in self.spec["conditions"].items():
            rs = [self.explain_rule(p, r, t, j) for r in rules]
            conds[name] = {"pass": all(r["pass"] for r in rs), "rules": rs}
        states = {}
        for st in self.spec["states"]:
            groups = st["any"] if "any" in st else [st["all"]]
            gs = []
            for g in groups:
                items = []
                for it in g:
                    if "rule" in it:
                        e = self.explain_rule(p, it["rule"], t, j)
                    else:
                        f = self.item_frame(p, it)
                        e = {"label": f"condition '{it['cond']}' (lag {it.get('lag', 0)}, within {it.get('within', 1)})",
                             "pass": bool(f.iat[t, j]), "cond": it["cond"]}
                    items.append(e)
                gs.append({"pass": all(i["pass"] for i in items), "items": items})
            states[st["name"]] = {"pass": any(g["pass"] for g in gs), "groups": gs}
        return {"conditions": conds, "states": states}
