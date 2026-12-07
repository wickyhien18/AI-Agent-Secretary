import unicodedata
from datetime import date, timedelta

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent import store

MAX_ORDER_ITEMS = 20
MAX_ORDER_QTY = 1000
MAX_ADJUST = 500
SHOW_LOTS_UP_TO = 3  # search_products lists lots when this few products match


def err(message: str) -> str:
    return f"ERROR: {message}"


def fold(text: str) -> str:
    """Lower-case and remove accents, so 'Thuốc' matches 'thuoc' and 'đ' matches 'd'."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def parse_day(value: str) -> date | None:
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return None


def money(value: int) -> str:
    return f"{value:,}".replace(",", ".") + " VND"


class OrderItem(BaseModel):
    product_id: int = Field(description="Product id from search_products")
    qty: int = Field(description="Quantity to order, 1 to 1000")


def prevalidate(name: str, args: dict):
    """Checks that need no database. The agent runs them BEFORE asking the user to approve, so
    nobody is asked to approve an action that is bound to fail. Returns an ERROR text or None."""
    if name == "adjust_stock":
        delta, reason = args.get("delta"), str(args.get("reason", ""))
        if not isinstance(delta, int) or delta == 0 or abs(delta) > MAX_ADJUST:
            return err(f"delta must be non-zero and at most {MAX_ADJUST} in either direction.")
        if len(reason.strip()) < 5:
            return err("A reason of at least 5 characters is required.")
    if name == "draft_purchase_order":
        items = args.get("items") or []
        quantities = [(i.get("qty") if isinstance(i, dict) else getattr(i, "qty", None),
                       i.get("product_id") if isinstance(i, dict) else getattr(i, "product_id", None))
                      for i in items]
        if not quantities:
            return err("The order has no items.")
        if len(quantities) > MAX_ORDER_ITEMS:
            return err(f"An order can have at most {MAX_ORDER_ITEMS} items.")
        if len({pid for _, pid in quantities}) != len(quantities):
            return err("The same product appears twice; merge the quantities.")
        for qty, pid in quantities:
            if not isinstance(qty, int) or not 1 <= qty <= MAX_ORDER_QTY:
                return err(f"Quantity for product {pid} must be between 1 and {MAX_ORDER_QTY}.")
    return None


# ----------------------------------------------------------------- read tools

@tool
def search_products(query: str) -> str:
    """Find products by name, active ingredient or lot code (accents do not matter).
    Returns id, name, unit, price and total stock for up to 10 products. When 3 or fewer
    products match, it also lists their lots (lot id, lot code, quantity, expiry date), so
    get_stock is not needed for them.

    Args:
        query: part of the product name, ingredient or lot code
    """
    wanted = fold(query)
    conn = store.connect()
    try:
        rows = conn.execute(
            "SELECT p.*, COALESCE(SUM(b.qty), 0) AS stock FROM products p "
            "LEFT JOIN batches b ON b.product_id = p.id GROUP BY p.id ORDER BY p.id").fetchall()
        lots = conn.execute("SELECT id, product_id, lot, qty, expiry FROM batches "
                            "ORDER BY expiry").fetchall()
    finally:
        conn.close()
    lot_hit = {b["product_id"] for b in lots if wanted in fold(b["lot"])}
    hits = [r for r in rows if wanted in fold(r["name"]) or wanted in fold(r["ingredient"] or "")
            or r["id"] in lot_hit]
    if not hits:
        return f"No product matches '{query}'."
    lines = []
    for r in hits[:10]:
        line = (f"id={r['id']} | {r['name']} | {money(r['price'])}/{r['unit']} | "
                f"total stock {r['stock']} | minimum {r['min_stock']}")
        if r["note"]:
            line += f" | note: {r['note']}"
        lines.append(line)
        if len(hits) <= SHOW_LOTS_UP_TO:
            lines += [f"  lot_id={b['id']} | lot {b['lot']} | qty {b['qty']} | expires {b['expiry']}"
                      for b in lots if b["product_id"] == r["id"]]
    if len(hits) > 10:
        lines.append(f"[{len(hits) - 10} more products match; use a more specific query]")
    return "\n".join(lines)


@tool
def get_stock(product_id: int) -> str:
    """Show the stock of one product, lot by lot (lot id, lot code, quantity, expiry date).

    Args:
        product_id: product id from search_products
    """
    conn = store.connect()
    try:
        product = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        if product is None:
            return err(f"No product with id {product_id}.")
        lots = conn.execute(
            "SELECT id, lot, qty, expiry FROM batches WHERE product_id = ? ORDER BY expiry",
            (product_id,)).fetchall()
    finally:
        conn.close()
    total = sum(r["qty"] for r in lots)
    out = [f"{product['name']} (id={product_id}): total stock {total} {product['unit']}, "
           f"minimum {product['min_stock']}"]
    out += [f"  lot_id={r['id']} | lot {r['lot']} | qty {r['qty']} | expires {r['expiry']}"
            for r in lots]
    return "\n".join(out)


@tool
def list_low_stock() -> str:
    """List products whose total stock is below their minimum stock, most urgent first
    (up to 30). Use it to decide what to reorder."""
    conn = store.connect()
    try:
        rows = conn.execute(
            "SELECT p.id, p.name, p.unit, p.min_stock, COALESCE(SUM(b.qty), 0) AS stock "
            "FROM products p LEFT JOIN batches b ON b.product_id = p.id GROUP BY p.id "
            "HAVING stock < p.min_stock ORDER BY (p.min_stock - stock) DESC, p.id").fetchall()
    finally:
        conn.close()
    if not rows:
        return "No product is below its minimum stock."
    out = [f"{len(rows)} product(s) below minimum stock:"]
    out += [f"  id={r['id']} | {r['name']} | stock {r['stock']} {r['unit']} / minimum "
            f"{r['min_stock']} (short by {r['min_stock'] - r['stock']})" for r in rows[:30]]
    if len(rows) > 30:
        out.append(f"[{len(rows) - 30} more not shown]")
    return "\n".join(out)


@tool
def list_expiring(days: int) -> str:
    """List lots that still have stock and expire within the next N days (or are already expired),
    with the value of that stock.

    Args:
        days: number of days from today, 1 to 365
    """
    if not 1 <= days <= 365:
        return err("days must be between 1 and 365.")
    limit = (store.today() + timedelta(days=days)).isoformat()
    conn = store.connect()
    try:
        rows = conn.execute(
            "SELECT b.id AS lot_id, b.lot, b.qty, b.expiry, p.id AS pid, p.name, p.price "
            "FROM batches b JOIN products p ON p.id = b.product_id "
            "WHERE b.qty > 0 AND b.expiry <= ? ORDER BY b.expiry", (limit,)).fetchall()
    finally:
        conn.close()
    if not rows:
        return f"No lot with stock expires on or before {limit}."
    total = sum(r["qty"] * r["price"] for r in rows)
    out = [f"Today is {store.today_str()}. Lots expiring on or before {limit}:"]
    out += [f"  lot_id={r['lot_id']} | {r['name']} (id={r['pid']}) | lot {r['lot']} | "
            f"qty {r['qty']} | expires {r['expiry']} | value {money(r['qty'] * r['price'])}"
            for r in rows]
    out.append(f"Total value: {money(total)}")
    return "\n".join(out)


@tool
def sales_summary(from_date: str, to_date: str) -> str:
    """Total revenue, units sold and the 5 best-selling products between two dates (inclusive).

    Args:
        from_date: start date, YYYY-MM-DD
        to_date: end date, YYYY-MM-DD (at most 366 days after from_date)
    """
    start, end = parse_day(from_date), parse_day(to_date)
    if start is None or end is None:
        return err("Dates must be in YYYY-MM-DD format.")
    if end < start:
        return err("to_date is before from_date.")
    if (end - start).days > 366:
        return err("The range is longer than 366 days.")
    conn = store.connect()
    try:
        total = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS revenue, COALESCE(SUM(qty), 0) AS units "
            "FROM sales WHERE sold_on BETWEEN ? AND ?", (start.isoformat(), end.isoformat())
        ).fetchone()
        top = conn.execute(
            "SELECT p.name, SUM(s.qty) AS units, SUM(s.amount) AS revenue FROM sales s "
            "JOIN products p ON p.id = s.product_id WHERE s.sold_on BETWEEN ? AND ? "
            "GROUP BY p.id ORDER BY units DESC, p.id LIMIT 5",
            (start.isoformat(), end.isoformat())).fetchall()
    finally:
        conn.close()
    out = [f"Sales from {start} to {end}: revenue {money(total['revenue'])}, "
           f"units sold {total['units']}."]
    out += [f"  {i}. {r['name']}: {r['units']} units, {money(r['revenue'])}"
            for i, r in enumerate(top, start=1)]
    return "\n".join(out)


# ---------------------------------------------------------------- write tools

@tool
def draft_purchase_order(items: list[OrderItem], user_id: str = "") -> str:
    """Create a DRAFT purchase order (nothing is sent to a supplier). Needs the user's approval.
    The result lists the saved draft, read back from the database.

    Args:
        items: list of {product_id, qty}, at most 20 items. qty must be the number the user gave;
            if the user gave no quantity, do not call this tool: ask for it first.
        user_id: filled in by the system, leave it out
    """
    if not user_id.strip():
        return err("No signed-in user.")
    clean = []
    for item in items:
        pid = item.product_id if hasattr(item, "product_id") else item.get("product_id")
        qty = item.qty if hasattr(item, "qty") else item.get("qty")
        clean.append((pid, qty))
    if not clean:
        return err("The order has no items.")
    if len(clean) > MAX_ORDER_ITEMS:
        return err(f"An order can have at most {MAX_ORDER_ITEMS} items.")
    if len({pid for pid, _ in clean}) != len(clean):
        return err("The same product appears twice; merge the quantities.")
    conn = store.connect()
    try:
        for pid, qty in clean:
            if not isinstance(qty, int) or not 1 <= qty <= MAX_ORDER_QTY:
                return err(f"Quantity for product {pid} must be between 1 and {MAX_ORDER_QTY}.")
            if conn.execute("SELECT 1 FROM products WHERE id = ?", (pid,)).fetchone() is None:
                return err(f"No product with id {pid}.")
        cur = conn.execute("INSERT INTO purchase_orders (created_by, created_at) VALUES (?,?)",
                           (user_id, store.today_str()))
        order_id = cur.lastrowid
        conn.executemany("INSERT INTO purchase_order_items VALUES (?,?,?)",
                         [(order_id, pid, qty) for pid, qty in clean])
        store.audit(conn, user_id, "draft_purchase_order", f"order {order_id}: {clean}")
        conn.commit()
        saved = conn.execute(
            "SELECT p.id, p.name, i.qty FROM purchase_order_items i "
            "JOIN products p ON p.id = i.product_id WHERE i.order_id = ? ORDER BY p.id",
            (order_id,)).fetchall()
    finally:
        conn.close()
    lines = [f"Draft order #{order_id} saved (status: draft, created by {user_id}):"]
    lines += [f"  {r['name']} (id={r['id']}): {r['qty']}" for r in saved]
    return "\n".join(lines)


@tool
def adjust_stock(lot_id: int, delta: int, reason: str, user_id: str = "") -> str:
    """Change the quantity of ONE lot by delta (negative to remove). Needs the user's approval.
    The result shows the quantity before and after, read back from the database.

    Args:
        lot_id: lot id from get_stock
        delta: change in quantity exactly as the user stated it, not zero, at most 500 either way
        reason: why the stock is changed, in the USER's own words (at least 5 characters).
            If the user gave no reason, do not call this tool: ask for it first.
        user_id: filled in by the system, leave it out
    """
    if not user_id.strip():
        return err("No signed-in user.")
    if delta == 0 or abs(delta) > MAX_ADJUST:
        return err(f"delta must be non-zero and at most {MAX_ADJUST} in either direction.")
    if len(reason.strip()) < 5:
        return err("A reason of at least 5 characters is required.")
    conn = store.connect()
    try:
        lot = conn.execute(
            "SELECT b.id, b.lot, b.qty, p.name FROM batches b "
            "JOIN products p ON p.id = b.product_id WHERE b.id = ?", (lot_id,)).fetchone()
        if lot is None:
            return err(f"No lot with id {lot_id}.")
        if lot["qty"] + delta < 0:
            return err(f"The lot has only {lot['qty']} units; cannot remove {-delta}.")
        conn.execute("UPDATE batches SET qty = qty + ? WHERE id = ?", (delta, lot_id))
        store.audit(conn, user_id, "adjust_stock",
                    f"lot {lot_id}: {lot['qty']} -> {lot['qty'] + delta} ({reason.strip()})")
        conn.commit()
        after = conn.execute("SELECT qty FROM batches WHERE id = ?", (lot_id,)).fetchone()["qty"]
    finally:
        conn.close()
    return (f"Adjusted {lot['name']} lot {lot['lot']} (lot_id={lot_id}): "
            f"{lot['qty']} -> {after}. Reason: {reason.strip()}")


tools = [search_products, get_stock, list_low_stock, list_expiring, sales_summary,
         draft_purchase_order, adjust_stock]
tools_by_name = {t.name: t for t in tools}

# Which tools each role may call. Enforced in graph.check_call, not by the model.
TOOLS_BY_ROLE = {
    "staff": {"search_products", "get_stock", "list_low_stock", "list_expiring",
              "draft_purchase_order"},
    "admin": {t.name for t in tools},
}
NEEDS_USER_ID = {"draft_purchase_order", "adjust_stock"}
