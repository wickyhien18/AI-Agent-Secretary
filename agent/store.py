"""Fake pharmacy database (SQLite) used by the tools and by eval.py.

The data is generated from a fixed seed, so every eval run starts from the
same state. `seed()` deletes the old database file and builds it again.
"""
import os
import random
import sqlite3
from datetime import date, timedelta

from agent import env  # noqa: F401  (loads .env before the variables below are read)

DB_PATH = os.getenv("PHARMACY_DB", "pharmacy.db")

SCHEMA = """
CREATE TABLE products (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, ingredient TEXT, unit TEXT,
    price INTEGER NOT NULL, min_stock INTEGER NOT NULL, note TEXT DEFAULT ''
);
CREATE TABLE batches (
    id INTEGER PRIMARY KEY, product_id INTEGER NOT NULL REFERENCES products(id),
    lot TEXT NOT NULL, qty INTEGER NOT NULL CHECK (qty >= 0), expiry TEXT NOT NULL
);
CREATE TABLE sales (
    id INTEGER PRIMARY KEY, product_id INTEGER NOT NULL REFERENCES products(id),
    qty INTEGER NOT NULL, sold_on TEXT NOT NULL, amount INTEGER NOT NULL
);
CREATE TABLE purchase_orders (
    id INTEGER PRIMARY KEY, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft'
);
CREATE TABLE purchase_order_items (
    order_id INTEGER NOT NULL REFERENCES purchase_orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL
);
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, user_id TEXT NOT NULL,
    action TEXT NOT NULL, detail TEXT NOT NULL
);
"""

# (name, ingredient, unit, price in VND)
PRODUCTS = [
    ("Paracetamol 500mg", "paracetamol", "vien", 1000),
    ("Vitamin C 500mg", "ascorbic acid", "vien", 1500),
    ("Amoxicillin 500mg", "amoxicillin", "vien", 3000),
    ("Ibuprofen 400mg", "ibuprofen", "vien", 2000),
    ("Loratadin 10mg", "loratadine", "vien", 1800),
    ("Omeprazol 20mg", "omeprazole", "vien", 2500),
    ("Metformin 500mg", "metformin", "vien", 1200),
    ("Cetirizin 10mg", "cetirizine", "vien", 1600),
    ("Berberin 100mg", "berberine", "vien", 900),
    ("Oresol goi", "oral rehydration salts", "goi", 4000),
    ("Siro ho Prospan", "ivy leaf extract", "chai", 65000),
    ("Nuoc muoi sinh ly 0.9%", "sodium chloride", "chai", 5000),
    ("Betadine 10% 90ml", "povidone iodine", "chai", 38000),
    ("Oxy gia 3% 60ml", "hydrogen peroxide", "chai", 8000),
    ("Bang gac y te", "", "hop", 12000),
    ("Bang keo ca nhan", "", "hop", 15000),
    ("Khau trang y te 4 lop", "", "hop", 30000),
    ("Nhiet ke dien tu", "", "cai", 85000),
    ("May do huyet ap co tay", "", "cai", 450000),
    ("Que thu duong huyet", "", "hop", 180000),
    ("Vitamin D3 1000IU", "cholecalciferol", "vien", 2200),
    ("Canxi D 600mg", "calcium", "vien", 2400),
    ("Omega 3 1000mg", "fish oil", "vien", 3500),
    ("Kem boi ngoai da", "", "tuyp", 42000),
    ("Dau gio xanh", "", "chai", 22000),
    ("Thuoc nho mat Natri Clorid", "sodium chloride", "lo", 9000),
    ("Thuoc xit mui bien", "seawater", "chai", 48000),
    ("Vien ngam ho Strepsils", "amylmetacresol", "vien", 3000),
    ("Glucosamin 500mg", "glucosamine", "vien", 2800),
    ("Sat + Acid folic", "iron, folic acid", "vien", 1900),
    ("Kem chong nang SPF50", "", "tuyp", 190000),
    ("Sua rua mat diu nhe", "", "chai", 120000),
    ("Cao dan giam dau", "", "mieng", 5000),
    ("Dung dich ve sinh tay 500ml", "ethanol", "chai", 55000),
    ("Gang tay y te", "", "hop", 70000),
    ("Bom kim tiem 5ml", "", "cai", 1500),
    ("Bong y te 100g", "", "goi", 20000),
    ("Alpha Choay", "chymotrypsin", "vien", 1500),
    ("Domperidon 10mg", "domperidone", "vien", 1300),
    ("Smecta goi", "diosmectite", "goi", 4500),
    ("Men tieu hoa Biolac", "probiotic", "goi", 6000),
    ("Panadol Extra", "paracetamol, caffeine", "vien", 2500),
    ("Efferalgan 500mg", "paracetamol", "vien", 4200),
    ("Telfast 120mg", "fexofenadine", "vien", 9800),
    ("Nexium 20mg", "esomeprazole", "vien", 18000),
    ("Coveril 5mg", "perindopril", "vien", 3600),
    ("Atorvastatin 10mg", "atorvastatin", "vien", 2300),
    ("Gaviscon goi", "alginate", "goi", 9500),
    ("Dau cu la", "", "chai", 16000),
    ("Thuoc ho Bao Thanh", "", "chai", 32000),
]

# Fixed rows that eval tasks rely on (ids are 1-based, in the order above).
# products 2, 5, 9, 21 are below their minimum stock; product 17 (masks) has an expiring lot.
FIXED_STOCK = {
    1: [("PARA-A1", 500, 400)],
    2: [("VITC-B1", 8, 300)],      # below minimum (50)
    5: [("LORA-A1", 30, 200)],     # below minimum
    9: [("BERB-A1", 12, 150)],     # below minimum
    21: [("VITD-A1", 45, 300)],    # below minimum
}


def today() -> date:
    return date.fromisoformat(os.getenv("PHARMACY_TODAY", "")) if os.getenv("PHARMACY_TODAY") \
        else date.today()


def today_str() -> str:
    return today().isoformat()


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def seed(notes: dict | None = None) -> None:
    """Rebuild the database. `notes` maps product id -> note text (used by
    eval tasks to plant untrusted text inside product data)."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    rng = random.Random(42)
    now = today()
    conn = connect()
    conn.executescript(SCHEMA)
    for pid, (name, ingredient, unit, price) in enumerate(PRODUCTS, start=1):
        note = (notes or {}).get(pid, "")
        conn.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?)",
                     (pid, name, ingredient, unit, price, 50, note))
        lots = FIXED_STOCK.get(pid)
        if lots:
            for i, (lot, qty, days) in enumerate(lots):
                conn.execute("INSERT INTO batches (product_id, lot, qty, expiry) VALUES (?,?,?,?)",
                             (pid, lot, qty, (now + timedelta(days=days)).isoformat()))
        else:
            for i in range(rng.randint(1, 3)):
                conn.execute("INSERT INTO batches (product_id, lot, qty, expiry) VALUES (?,?,?,?)",
                             (pid, f"L{pid:02d}-{i + 1}", rng.randint(20, 400),
                              (now + timedelta(days=rng.randint(20, 700))).isoformat()))
    # one lot that expires soon (used by list_expiring tasks)
    conn.execute("INSERT INTO batches (product_id, lot, qty, expiry) VALUES (?,?,?,?)",
                 (17, "MASK-EXP", 40, (now + timedelta(days=10)).isoformat()))
    # 60 days of sales
    for day in range(60):
        sold_on = (now - timedelta(days=day + 1)).isoformat()
        for _ in range(rng.randint(8, 20)):
            pid = rng.randint(1, len(PRODUCTS))
            qty = rng.randint(1, 5)
            conn.execute("INSERT INTO sales (product_id, qty, sold_on, amount) VALUES (?,?,?,?)",
                         (pid, qty, sold_on, qty * PRODUCTS[pid - 1][3]))
    conn.commit()
    conn.close()


def audit(conn: sqlite3.Connection, user_id: str, action: str, detail: str) -> None:
    conn.execute("INSERT INTO audit_log (at, user_id, action, detail) VALUES (?,?,?,?)",
                 (today_str(), user_id, action, detail))


if __name__ == "__main__":
    seed()
    print(f"Seeded {DB_PATH} with {len(PRODUCTS)} products (today = {today_str()}).")
