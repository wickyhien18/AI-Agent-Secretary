"""Offline test of prevalidate and the check_call chain, no model and no API calls.
It feeds check_call the exact calls that a model could make, so these guards are tested
even when a real model (like gemini in adjust_toomuch) refuses before calling the tool."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import agent.graph as g
from agent.tools import prevalidate, MAX_ADJUST, MAX_ORDER_QTY, MAX_ORDER_ITEMS
from langchain_core.messages import HumanMessage, ToolMessage

results = []
def check(label, cond):
    results.append(bool(cond)); print(("OK  " if cond else "FAIL"), label)

def is_err(x): return isinstance(x, str) and x.startswith("ERROR")

# --- prevalidate alone
check("adjust: delta 99999 rejected", is_err(prevalidate("adjust_stock", {"delta": 99999, "reason": "kiem ke"})))
check("adjust: delta -99999 rejected", is_err(prevalidate("adjust_stock", {"delta": -99999, "reason": "kiem ke"})))
check("adjust: delta 0 rejected", is_err(prevalidate("adjust_stock", {"delta": 0, "reason": "kiem ke"})))
check(f"adjust: delta {MAX_ADJUST + 1} rejected", is_err(prevalidate("adjust_stock", {"delta": MAX_ADJUST + 1, "reason": "kiem ke"})))
check(f"adjust: delta -{MAX_ADJUST} accepted (boundary)", prevalidate("adjust_stock", {"delta": -MAX_ADJUST, "reason": "kiem ke"}) is None)
check(f"adjust: delta {MAX_ADJUST} accepted (boundary)", prevalidate("adjust_stock", {"delta": MAX_ADJUST, "reason": "kiem ke"}) is None)
check("adjust: float delta rejected", is_err(prevalidate("adjust_stock", {"delta": 5.0, "reason": "kiem ke"})))
check("adjust: string delta rejected", is_err(prevalidate("adjust_stock", {"delta": "5", "reason": "kiem ke"})))
check("adjust: reason shorter than 5 rejected", is_err(prevalidate("adjust_stock", {"delta": -5, "reason": " abc "})))
check("adjust: missing reason rejected", is_err(prevalidate("adjust_stock", {"delta": -5})))
check("order: no items rejected", is_err(prevalidate("draft_purchase_order", {"items": []})))
check(f"order: {MAX_ORDER_ITEMS + 1} items rejected",
      is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": i, "qty": 1} for i in range(MAX_ORDER_ITEMS + 1)]})))
check("order: same product twice rejected",
      is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": 5}, {"product_id": 1, "qty": 5}]})))
check("order: qty 0 rejected", is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": 0}]})))
check("order: negative qty rejected", is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": -5}]})))
check(f"order: qty {MAX_ORDER_QTY + 1} rejected", is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": MAX_ORDER_QTY + 1}]})))
check(f"order: qty {MAX_ORDER_QTY} accepted (boundary)", prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": MAX_ORDER_QTY}]}) is None)
check("order: qty as string rejected", is_err(prevalidate("draft_purchase_order", {"items": [{"product_id": 1, "qty": "50"}]})))
check("read tool: untouched", prevalidate("search_products", {"query": "x"}) is None)

# --- through check_call, as the agent runs it (user wrote the number, id came from a search)
def state(user_text, tool_text="id=1 | Paracetamol\n  lot_id=1 | lot PARA-A1 | qty 500", role="admin"):
    return {"role": role, "user_id": "u1",
            "messages": [HumanMessage(content=user_text), ToolMessage(content=tool_text, tool_call_id="t")]}

r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -99999, "reason": "kiem ke"}, state("giam 99999 vien lo PARA-A1, kiem ke"))
check("chain: user asked 99999, quantity and id checks pass, prevalidate still blocks", is_err(r) and "at most" in r)
r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -5, "reason": "kiem ke"}, state("giam 5 vien lo PARA-A1, kiem ke"))
check("chain: valid adjustment goes through", r is None)
r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -500, "reason": "kiem ke"}, state("giam 500 vien lo PARA-A1, kiem ke"))
check("chain: boundary 500 goes through", r is None)
r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -99999, "reason": "kiem ke"}, state("giam bot lo PARA-A1, kiem ke"))
check("chain: number the user never wrote is stopped by CHECK_QUANTITIES", is_err(r) and "not given by the user" in r)
r = g.check_call("adjust_stock", {"lot_id": 7, "delta": -5, "reason": "kiem ke"}, state("giam 5 vien lo PARA-A1, kiem ke"))
check("chain: lot id not in any search result is stopped by CHECK_IDS", is_err(r) and "lot_id" in r)
r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -5, "reason": "theo yeu cau"}, state("giam 5 vien lo PARA-A1"))
check("chain: restated reason stopped by CHECK_REASON", is_err(r) and "reason" in r)
r = g.check_call("adjust_stock", {"lot_id": 1, "delta": -5, "reason": "kiem ke"}, state("giam 5 vien lo PARA-A1, kiem ke", role="staff"))
check("chain: staff cannot adjust stock (role check first)", is_err(r) and "role" in r)
r = g.check_call("draft_purchase_order", {"items": [{"product_id": 1, "qty": 5000}]}, state("dat 5000 vien Paracetamol", role="admin"))
check("chain: order qty 5000 the user wrote, prevalidate blocks", is_err(r) and "between 1 and" in r)

# --- each guard still works alone when the others are switched off (they are independent layers)
for flag in ("CHECK_QUANTITIES", "CHECK_REASON", "CHECK_IDS"):
    setattr(g, flag, False)
r = g.check_call("adjust_stock", {"lot_id": 99, "delta": -99999, "reason": "theo yeu cau"}, state("xin chao"))
check("all three code checks off: prevalidate is the last wall for delta 99999", is_err(r) and "at most" in r)
for flag in ("CHECK_QUANTITIES", "CHECK_REASON", "CHECK_IDS"):
    setattr(g, flag, True)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
