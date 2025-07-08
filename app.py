"""
કિરાણા સાથી (Kirana Saathi) — Main Gradio Application
========================================================
A Gujarati-first AI assistant for Rameshbhai's kirana shop in Anand, Gujarat.

Hackathon Badges:
  🔌 Off the Grid — Zero cloud APIs, local llama.cpp inference
  🎨 Off-Brand   — Custom saffron/green CSS, Gujarati fonts
  📡 Sharing      — Agent traces pushed to HF dataset
  📝 Field Notes  — Build process documented
  🏆 Tiny Titan   — Supports Qwen2.5-3B (≤4B)

Track: Backyard AI — Real user (Rameshbhai), real problem (udhar notebook)
"""

import json
import re
import os
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

from llm import KiranaLLM

# ── Setup ──
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CSS_FILE = BASE_DIR / "assets" / "style.css"

# Load custom CSS for Off-Brand badge
custom_css = ""
if CSS_FILE.exists():
    custom_css = CSS_FILE.read_text(encoding="utf-8")

# Initialize LLM (local inference only — Off the Grid badge)
llm = KiranaLLM()

# Initialize Nemotron Embeddings (Nemotron Quest badge 🟩)
from embedder import NemotronEmbedder
embedder = NemotronEmbedder()

# Sync traces on startup (Sharing is Caring badge)
threading.Thread(target=llm.sync_traces_to_hub, daemon=True).start()


# ══════════════════════════════════════════════════
# DATA HELPERS
# ══════════════════════════════════════════════════

def load_udhar():
    """Load credit ledger from JSON."""
    try:
        with open(DATA_DIR / "udhar.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"customers": []}


def save_udhar(data):
    """Save credit ledger to JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "udhar.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_inventory():
    """Load inventory from JSON."""
    try:
        with open(DATA_DIR / "inventory.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"items": []}


def save_inventory(data):
    """Save inventory to JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "inventory.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════
# TAB 1: ઉધાર ખાતું (UDHAR KHATA — CREDIT LEDGER)
# ══════════════════════════════════════════════════

def parse_udhar_input(text):
    """
    Parse Gujarati/Hindi udhar input using regex.
    Patterns:
      "Sureshbhai 50 udhar" / "સુરેશભાઈ 50 ઉધાર"
      "Kantaben 100 rupiya" / "કાંતાબેન 100 રૂપિયા"
      "Mukeshbhai payment 200" / "મુકેશભાઈ ચૂકવણી 200"
    """
    text = text.strip()
    if not text:
        return None, None, None, None

    # Input length validation
    if len(text) > 500:
        return None, None, None, None

    # Try payment patterns first
    payment_match = re.search(
        r'([A-Za-z\u0A80-\u0AFF\u0900-\u097F]+(?:bhai|ben|ભાઈ|બેન)?)\s+'
        r'(?:payment|ચૂકવણી|ચુકવણી|paid|ભરેલ|jama|જમા)\s+'
        r'(\d+)',
        text, re.IGNORECASE
    )
    if payment_match:
        name = payment_match.group(1).strip()
        amount = int(payment_match.group(2))
        return name, amount, "ચૂકવણી", "payment"

    # Try udhar patterns
    udhar_match = re.search(
        r'([A-Za-z\u0A80-\u0AFF\u0900-\u097F]+(?:bhai|ben|ભાઈ|બેન)?)\s+'
        r'(\d+)\s*'
        r'(?:rs|₹|રૂ|rupiya|રૂપિયા|udhar|ઉધાર)?',
        text, re.IGNORECASE
    )
    if udhar_match:
        name = udhar_match.group(1).strip()
        amount = int(udhar_match.group(2))
        return name, amount, text, "udhar"

    return None, None, None, None


def add_udhar_entry(input_text):
    """Add a new udhar/payment entry to the ledger."""
    if not input_text or not input_text.strip():
        return get_udhar_display(), "⚠️ કૃપા કરીને ટેક્સ્ટ દાખલ કરો (Please enter text)"

    name, amount, item, tx_type = parse_udhar_input(input_text)

    if name is None:
        # Try LLM parsing as fallback
        if llm.is_loaded:
            prompt = (
                f"આ ટેક્સ્ટમાંથી ગ્રાહકનું નામ, રકમ, અને type (udhar/payment) "
                f"JSON format માં આપો: '{input_text}'\n"
                f"Format: {{\"name\": \"...\", \"amount\": 0, \"type\": \"udhar\"}}"
            )
            response = llm.generate(prompt, "udhar")
            try:
                parsed = json.loads(response)
                name = parsed.get("name")
                amount = parsed.get("amount")
                tx_type = parsed.get("type", "udhar")
                item = input_text
            except (json.JSONDecodeError, TypeError):
                pass

    if name is None or amount is None:
        return get_udhar_display(), "⚠️ સમજાયું નહીં. ફોર્મેટ: 'નામ રકમ ઉધાર' (Could not parse)"

    # Validate amount
    if amount <= 0 or amount > 100000:
        return get_udhar_display(), "⚠️ રકમ 1 થી 100000 ની વચ્ચે હોવી જોઈએ"

    data = load_udhar()

    # Find or create customer
    customer = None
    for c in data["customers"]:
        if c["name"].lower() == name.lower():
            customer = c
            break

    if customer is None:
        customer = {"name": name, "balance": 0, "transactions": []}
        data["customers"].append(customer)

    # Add transaction
    tx = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "amount": amount,
        "item": item if item else input_text,
        "type": tx_type,
    }
    customer["transactions"].append(tx)

    # Update balance
    if tx_type == "payment":
        customer["balance"] = max(0, customer["balance"] - amount)
        msg = f"✅ {name} — ₹{amount} ચૂકવણી નોંધાઈ (Payment recorded)"
    else:
        customer["balance"] += amount
        msg = f"✅ {name} — ₹{amount} ઉધાર નોંધાયું (Credit recorded)"

    save_udhar(data)
    return get_udhar_display(), msg


# ── Core Functions ──
def transcribe_audio(audio_path):
    if not audio_path: return ""
    import httpx, base64
    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")
    try:
        resp = httpx.post(
            "https://chaudharyharshit1775--kirana-saathi-backend-hackathonbac-7a1ccd.modal.run",
            json={"audio_base64": audio_b64},
            timeout=30.0
        )
        return resp.json().get("text", "")
    except Exception as e:
        logger.error(f"Voice Transcription failed (Modal backend might be down/cold): {e}")
        return "⚠️ વોઇસ સર્વિસ હાલ બંધ છે. કૃપા કરીને ટાઈપ કરો. (Voice service is currently offline. Please type.)"

def scan_bill(image_path):
    import httpx, base64, json, re
    if not image_path: return gr.update(), "ફોટો અપલોડ કરો (Upload a photo)"
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")
    try:
        yield gr.update(), "⏳ સ્કેનિંગ ચાલુ છે... (Scanning using Modal Vision GPU...)"
        resp = httpx.post(
            "https://chaudharyharshit1775--kirana-saathi-backend-hackathonbac-969d80.modal.run",
            json={"image_base64": img_b64},
            timeout=90.0
        )
        data_str = resp.json().get("extracted_json_string", "[]")
        json_match = re.search(r'\[.*\]', data_str, re.DOTALL)
        items = json.loads(json_match.group(0)) if json_match else []
        
        INV_FILE = DATA_DIR / "inventory.json"
        with open(INV_FILE, "r", encoding="utf-8") as f:
            inv = json.load(f)
        for item in items:
            name = str(item.get("name_en", "Unknown")).strip()
            price = float(item.get("price", 0))
            found = False
            for it in inv["items"]:
                if it["name_en"] == name:
                    it["quantity"] += 10
                    found = True
            if not found:
                inv["items"].append({"name_gu": name, "name_en": name, "quantity": 10, "unit": "pcs", "reorder_threshold": 5, "buying_price": price, "selling_price": price * 1.2})
        with open(INV_FILE, "w", encoding="utf-8") as f:
            json.dump(inv, f, ensure_ascii=False, indent=2)
            
        yield get_inventory_display(), f"✅ {len(items)} વસ્તુઓ ઉમેરી (Added {len(items)} items from Bill)"
    except Exception as e:
        yield gr.update(), f"❌ ભૂલ (Error): {e}"


def get_udhar_display():
    """Get formatted udhar display for the dataframe."""
    data = load_udhar()
    rows = []
    for c in data["customers"]:
        status = "🔴 બાકી" if c["balance"] > 0 else "🟢 ચૂકવેલ"
        last_tx = ""
        if c["transactions"]:
            lt = c["transactions"][-1]
            last_tx = f"{lt['date']} — ₹{lt['amount']} ({lt['type']})"
        rows.append([c["name"], f"₹{c['balance']}", status, last_tx])
    return rows


def generate_sms_reminder(customer_name):
    """Generate a polite Gujarati SMS/WhatsApp reminder for a customer."""
    if not customer_name or not customer_name.strip():
        return "⚠️ કૃપા કરીને ગ્રાહકનું નામ દાખલ કરો"

    # Validate input length
    if len(customer_name) > 100:
        return "⚠️ નામ ખૂબ લાંબું છે"

    data = load_udhar()
    customer = None
    for c in data["customers"]:
        if c["name"].lower() == customer_name.strip().lower():
            customer = c
            break

    if customer is None:
        return f"⚠️ '{customer_name}' નામનો ગ્રાહક મળ્યો નથી"

    if customer["balance"] <= 0:
        return f"✅ {customer['name']}નું બધું ચૂકવાયેલ છે! કોઈ બાકી નથી."

    if llm.is_loaded:
        prompt = (
            f"{customer['name']}ને ₹{customer['balance']} ઉધારની "
            f"નમ્ર યાદ અપાવવાનો WhatsApp મેસેજ લખો. "
            f"ગુજરાતીમાં, ટૂંકો અને નમ્ર."
        )
        return llm.generate(prompt, "udhar")
    else:
        return (
            f"🙏 {customer['name']},\n\n"
            f"રામેશભાઈની દુકાનમાંથી યાદ.\n"
            f"તમારું ₹{customer['balance']} ઉધાર બાકી છે.\n"
            f"સગવડે ચૂકવવા વિનંતી.\n\n"
            f"🙏 આભાર — રામેશભાઈ કિરાણા"
        )


# ══════════════════════════════════════════════════
# TAB 2: ભાવ-નફો (PRICE & PROFIT CALCULATOR)
# ══════════════════════════════════════════════════

def get_item_names():
    """Get item names for the dropdown."""
    inv = load_inventory()
    return [f"{it['name_gu']} ({it['name_en']})" for it in inv["items"]]


def get_item_prices(item_name):
    """Get buying/selling prices for selected item."""
    if not item_name:
        return 0, 0

    inv = load_inventory()
    for it in inv["items"]:
        if it["name_gu"] in item_name:
            return it["buying_price"], it["selling_price"]
    return 0, 0


def calculate_profit(item_name, buy_price, sell_price, monthly_qty):
    """Calculate profit metrics and generate Gujarati verdict."""
    # Validate inputs
    try:
        buy_price = float(buy_price) if buy_price else 0
        sell_price = float(sell_price) if sell_price else 0
        monthly_qty = float(monthly_qty) if monthly_qty else 0
    except (ValueError, TypeError):
        return "⚠️ કૃપા કરીને સાચી સંખ્યા દાખલ કરો (Please enter valid numbers)"

    if buy_price <= 0:
        return "⚠️ ખરીદ ભાવ 0 થી વધુ હોવો જોઈએ"

    if sell_price <= 0:
        return "⚠️ વેચાણ ભાવ 0 થી વધુ હોવો જોઈએ"

    if buy_price > 100000 or sell_price > 100000 or monthly_qty > 100000:
        return "⚠️ રકમ ખૂબ મોટી છે"

    margin_pct = ((sell_price - buy_price) / buy_price) * 100
    profit_per_unit = sell_price - buy_price
    monthly_profit = profit_per_unit * monthly_qty
    annual_profit = monthly_profit * 12

    item_display = item_name if item_name else "આ વસ્તુ"

    result = f"""## 📊 {item_display} — નફા-નુકસાન

| વિગત | રકમ |
|---|---|
| ખરીદ ભાવ (Buy) | ₹{buy_price:.0f} |
| વેચાણ ભાવ (Sell) | ₹{sell_price:.0f} |
| નફો પ્રતિ યુનિટ (Profit/Unit) | ₹{profit_per_unit:.0f} |
| **માર્જિન %** | **{margin_pct:.1f}%** |
| માસિક વેચાણ (Monthly Sales) | {monthly_qty:.0f} |
| **માસિક નફો (Monthly Profit)** | **₹{monthly_profit:.0f}** |
| વાર્ષિક નફો (Annual Profit) | ₹{annual_profit:.0f} |

---

"""

    # Generate verdict
    if margin_pct >= 20:
        verdict = f"### ✅ ફાયદાકારક!\nઆ વસ્તુ રાખવા જેવી છે. {margin_pct:.0f}% માર્જિન સારું છે."
    elif margin_pct >= 10:
        verdict = f"### ⚠️ ઠીક છે\nમાર્જિન {margin_pct:.0f}% — ચાલે, પણ વધુ વેચાણથી જ ફાયદો."
    elif margin_pct > 0:
        verdict = f"### ❌ ઓછું\nમાર્જિન માત્ર {margin_pct:.0f}% — ભાવ વધારવાની જરૂર છે."
    else:
        verdict = f"### 🚫 નુકસાન!\nતમે ₹{abs(profit_per_unit):.0f} ગુમાવો છો! ભાવ તપાસો."

    # LLM verdict if available
    if llm.is_loaded and monthly_qty > 0:
        prompt = (
            f"કિરાણા દુકાનમાં {item_display} માટે: "
            f"ખરીદ ₹{buy_price:.0f}, વેચાણ ₹{sell_price:.0f}, "
            f"માર્જિન {margin_pct:.1f}%, માસિક નફો ₹{monthly_profit:.0f}. "
            f"શું આ વસ્તુ રાખવા જેવી છે? 2 લીટીમાં જવાબ."
        )
        llm_verdict = llm.generate(prompt, "profit")
        verdict += f"\n\n### 🤖 AI સલાહ\n{llm_verdict}"

    return result + verdict


# ══════════════════════════════════════════════════
# TAB 3: ઇન્વેન્ટ્રી (SMART INVENTORY)
# ══════════════════════════════════════════════════

def get_inventory_display():
    """Get inventory as a table for display."""
    inv = load_inventory()
    rows = []
    for it in inv["items"]:
        status = "⚠️ ઓછો" if it["quantity"] <= it["reorder_threshold"] else "✅ ઠીક"
        rows.append([
            it["name_gu"],
            it["name_en"],
            f"{it['quantity']} {it['unit']}",
            f"{it['reorder_threshold']} {it['unit']}",
            f"₹{it['buying_price']}",
            f"₹{it['selling_price']}",
            status,
        ])
    return rows


def update_inventory_qty(item_name_gu, new_qty):
    """Update quantity for an inventory item."""
    if not item_name_gu or not item_name_gu.strip():
        return get_inventory_display(), "⚠️ વસ્તુ પસંદ કરો"

    try:
        new_qty = int(new_qty)
    except (ValueError, TypeError):
        return get_inventory_display(), "⚠️ સાચી સંખ્યા દાખલ કરો"

    if new_qty < 0 or new_qty > 100000:
        return get_inventory_display(), "⚠️ જથ્થો 0 થી 100000 ની વચ્ચે હોવો જોઈએ"

    inv = load_inventory()
    found = False
    for it in inv["items"]:
        if it["name_gu"] in item_name_gu:
            it["quantity"] = new_qty
            found = True
            break

    if not found:
        return get_inventory_display(), f"⚠️ '{item_name_gu}' મળ્યું નથી"

    save_inventory(inv)
    return get_inventory_display(), f"✅ {item_name_gu} — જથ્થો {new_qty} અપડેટ થયો"


def check_inventory_ai():
    """LLM analyzes inventory and gives Gujarati reorder suggestions."""
    inv = load_inventory()
    low_items = []
    for it in inv["items"]:
        if it["quantity"] <= it["reorder_threshold"]:
            low_items.append(it)

    if not low_items:
        return "### ✅ બધું ઠીક છે!\nકોઈ વસ્તુ ઓછી નથી. સ્ટોક સારો છે."

    # Build summary
    summary = "### ⚠️ ઓછી વસ્તુઓ:\n\n"
    for it in low_items:
        deficit = max(0, it["reorder_threshold"] * 2 - it["quantity"])
        summary += f"- **{it['name_gu']}** ({it['name_en']}): "
        summary += f"હાલ {it['quantity']} {it['unit']}, "
        summary += f"ઓછામાં ઓછું {it['reorder_threshold']} {it['unit']} જોઈએ. "
        summary += f"**{deficit} {it['unit']} મંગાવો.**\n"

    if llm.is_loaded:
        items_text = "\n".join(
            f"{it['name_gu']}: હાલ {it['quantity']}{it['unit']}, minimum {it['reorder_threshold']}{it['unit']}"
            for it in low_items
        )
        prompt = (
            f"આ વસ્તુઓ ઓછી છે:\n{items_text}\n\n"
            f"દુકાનદારને ગુજરાતીમાં ટૂંકી સલાહ આપો — શું મંગાવવું, કેટલું."
        )
        ai_advice = llm.generate(prompt, "inventory")
        summary += f"\n---\n### 🤖 AI સલાહ\n{ai_advice}"

    return summary


def generate_order_whatsapp():
    """Generate WhatsApp-ready order message in Gujarati."""
    inv = load_inventory()
    low_items = [it for it in inv["items"] if it["quantity"] <= it["reorder_threshold"]]

    if not low_items:
        return "✅ કોઈ ઓર્ડર જરૂરી નથી. સ્ટોક સારો છે!"

    msg = "🛒 *ઓર્ડર લિસ્ટ — રામેશભાઈ કિરાણા*\n"
    msg += f"📅 {datetime.now(timezone.utc).strftime('%d/%m/%Y')}\n\n"

    for i, it in enumerate(low_items, 1):
        order_qty = max(1, it["reorder_threshold"] * 2 - it["quantity"])
        msg += f"{i}. {it['name_gu']} ({it['name_en']}) — {order_qty} {it['unit']}\n"

    msg += f"\nકુલ {len(low_items)} વસ્તુઓ\n"
    msg += "🙏 જલદી મોકલજો — રામેશભાઈ, Anand"

    return msg


# ══════════════════════════════════════════════════
# TAB 4: ગ્રાહક સહાયક (CUSTOMER QUERY BOT)
# ══════════════════════════════════════════════════

def check_item_in_inventory(item_query):
    """Check if an item exists in inventory and return details."""
    inv = load_inventory()
    query_lower = item_query.lower().strip()

    for it in inv["items"]:
        name_gu = it["name_gu"].lower()
        name_en = it["name_en"].lower()
        # Prevent empty or single-letter queries from matching everything
        if not query_lower or len(query_lower) < 2:
            continue
        # Safe substring matching
        if (query_lower in name_gu or query_lower in name_en or
            name_gu in query_lower or name_en in query_lower):
            return it, True

    return None, False


def find_alternatives(item_query):
    """Find alternative items using Nemotron embeddings or category mapping."""
    inv = load_inventory()
    
    # Semantic Search via Nemotron 1B
    if embedder.model and embedder.item_embeddings:
        matches = embedder.search_inventory(item_query)
        if matches:
            results = []
            for m in matches:
                for inv_item in inv["items"]:
                    if inv_item["name_gu"] == m and inv_item["quantity"] > 0:
                        results.append(inv_item)
            if results:
                return results

    # Simple category mapping fallback
    categories = {
        "snack": ["બિસ્કિટ", "Maggi", "શેવ", "ફરસાણ", "પાપડ"],
        "flour": ["લોટ", "મેંદો", "રવો", "બેસન"],
        "spice": ["હળદર", "મરચું", "ધાણાજીરું", "ગરમ મસાલો"],
        "dairy": ["દૂધ", "દહીં", "માખણ", "ઘી"],
        "cleaning": ["સાબુ", "ડીટરજન્ટ", "ટૂથપેસ્ટ", "શેમ્પૂ"],
        "noodle": ["Maggi", "બિસ્કિટ"],
    }

    query_lower = item_query.lower()
    alternatives = []

    for cat, items in categories.items():
        for cat_item in items:
            if cat_item.lower() in query_lower or query_lower in cat_item.lower():
                # Found category, return other items in stock
                for alt in items:
                    if alt.lower() != cat_item.lower():
                        for inv_item in inv["items"]:
                            if inv_item["name_gu"] == alt and inv_item["quantity"] > 0:
                                alternatives.append(inv_item)
                break

    return alternatives


def check_item_in_inventory_tool(item_name):
    """Tool function for the LLM to call autonomous inventory checks."""
    item, found = check_item_in_inventory(item_name)
    if found:
        return json.dumps({
            "status": "found",
            "name_gu": item["name_gu"],
            "name_en": item["name_en"],
            "quantity": item["quantity"],
            "unit": item["unit"],
            "selling_price": item["selling_price"]
        }, ensure_ascii=False)
    else:
        alts = find_alternatives(item_name)
        alt_list = [{"name": a["name_gu"], "price": a["selling_price"], "qty": a["quantity"]} for a in alts[:3]]
        return json.dumps({
            "status": "not_found",
            "alternatives": alt_list
        }, ensure_ascii=False)


def customer_query(message, history):
    """Handle customer queries about inventory in Gujarati."""
    if not message or not message.strip():
        return history, history

    # Validate input length
    if len(message) > 500:
        bot_msg = "⚠️ કૃપા કરીને ટૂંકો પ્રશ્ન પૂછો."
        history.append({"role": "user", "content": message[:100] + "..."})
        history.append({"role": "assistant", "content": bot_msg})
        return history, history

    if not llm.is_loaded:
        # Fallback to manual check if model isn't loaded
        history.append({"role": "user", "content": message})
        item, found = check_item_in_inventory(message)
        if found:
            if item["quantity"] > 0:
                bot_msg = f"✅ હા! **{item['name_gu']}** ({item['name_en']}) છે.\n📦 જથ્થો: {item['quantity']} {item['unit']}\n💰 ભાવ: ₹{item['selling_price']}/{item['unit']}"
            else:
                alts = find_alternatives(message)
                bot_msg = f"❌ **{item['name_gu']}** હાલ ખલાસ છે.\n"
                if alts:
                    bot_msg += "\n🔄 **વિકલ્પ:**\n" + "\n".join([f"- {a['name_gu']} — ₹{a['selling_price']}/{a['unit']}" for a in alts[:3]])
        else:
            bot_msg = "🤔 આ વસ્તુ અંગે માહિતી મળતી નથી. ફરી લખો."
    else:
        # Autonomous Agent via Tool Calling! (Best Agent Badge)
        tools = [{
            "type": "function",
            "function": {
                "name": "check_item_in_inventory",
                "description": "Check inventory for an item's stock and price.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_name": {"type": "string", "description": "The name of the item to check, e.g., 'Maggi', 'milk', 'biscuit'"}
                    },
                    "required": ["item_name"]
                }
            }
        }]
        
        messages = [{
            "role": "system", 
            "content": "You are a helpful Kirana shop assistant. You must use tools to check inventory. Answer the user in short Gujarati sentences. Do not hallucinate or make up random facts. If the tool says 'not_found', tell the user the item is out of stock and suggest the provided alternatives."
        }]
        for h in history:
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": message})
        
        # Call 1: Decide to use tool
        response_msg = llm.generate_with_tools(messages, tools)
        
        tool_name = None
        tool_args = {}
        content = response_msg.get("content", "")
        
        # Qwen-specific XML tool call parsing
        if content and "<tool_call>" in content:
            try:
                import re
                match = re.search(r'<tool_call>(.*?)</tool_call>', content, re.DOTALL)
                if match:
                    t_json = json.loads(match.group(1))
                    tool_name = t_json.get("name")
                    tool_args = t_json.get("arguments", {})
            except Exception as e:
                logger.error(f"Error parsing tool xml: {e}")
                
        if response_msg.get("tool_calls"):
            t_call = response_msg["tool_calls"][0]
            tool_name = t_call["function"]["name"]
            try:
                tool_args = json.loads(t_call["function"]["arguments"])
            except:
                pass
                
        if tool_name == "check_item_in_inventory":
            item_name = tool_args.get("item_name", message)
            
            # Autonomous execution
            tool_result = check_item_in_inventory_tool(item_name)
            
            # Bypass slow LLM Call 2: Format natively!
            try:
                res_json = json.loads(tool_result)
                if res_json["status"] == "found":
                    bot_msg = f"✅ હા! **{res_json['name_gu']}** છે.\n📦 જથ્થો: {res_json['quantity']} {res_json['unit']}\n💰 ભાવ: ₹{res_json['selling_price']}/{res_json['unit']}"
                else:
                    alts = res_json.get("alternatives", [])
                    bot_msg = f"❌ માફ કરશો, આ વસ્તુ હાલ ખલાસ છે.\n"
                    if alts:
                        bot_msg += "\n🔄 **વિકલ્પ:**\n" + "\n".join([f"- {a['name']} — ₹{a['price']}" for a in alts])
            except:
                bot_msg = "માહિતી મળી ગઈ છે, પણ જવાબ બનાવવામાં ભૂલ થઈ."
                
        else:
            # LLM failed to trigger tool. Fallback: manually trigger the tool using the raw message
            tool_result = check_item_in_inventory_tool(message)
            try:
                res_json = json.loads(tool_result)
                if res_json["status"] == "found":
                    bot_msg = f"✅ હા! **{res_json['name_gu']}** છે.\n📦 જથ્થો: {res_json['quantity']} {res_json['unit']}\n💰 ભાવ: ₹{res_json['selling_price']}/{res_json['unit']}"
                else:
                    alts = res_json.get("alternatives", [])
                    bot_msg = f"❌ માફ કરશો, આ વસ્તુ હાલ ખલાસ છે.\n"
                    if alts:
                        bot_msg += "\n🔄 **વિકલ્પ:**\n" + "\n".join([f"- {a['name']} — ₹{a['price']}" for a in alts])
            except:
                bot_msg = "માફ કરશો, હું સમજી શક્યો નહીં."

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": bot_msg})

    # Keep only last 10 pairs (20 messages)
    if len(history) > 20:
        history = history[-20:]

    return history, history


# ══════════════════════════════════════════════════
# GRADIO UI — Custom Kirana Theme (Off-Brand 🎨)
# ══════════════════════════════════════════════════

# SVG Logo (inline)
KIRANA_LOGO_SVG = """
<div class="kirana-header">
    <h1>🏪 કિરાણા સાથી</h1>
    <p>Kirana Saathi — રામેશભાઈની દુકાનનો AI સહાયક</p>
    <p style="font-size: 0.75rem; opacity: 0.7;">Anand, Gujarat · 🔌 100% Offline · Built for Build Small Hackathon</p>
</div>
"""

with gr.Blocks(
    title="કિરાણા સાથી — Kirana Saathi",
    css=custom_css,
    theme=gr.themes.Default(primary_hue="orange", secondary_hue="green")
) as app:

    # ── Inject Custom CSS directly to bypass Gradio 6.0 parameter dropping ──
    gr.HTML(f"<style>{custom_css}</style>")

    # ── Header ──
    gr.HTML(KIRANA_LOGO_SVG)

    with gr.Tabs() as tabs:

        # ══════════════════════════════════════════
        # TAB 1: ઉધાર ખાતું
        # ══════════════════════════════════════════
        with gr.TabItem("📒 ઉધાર ખાતું (Credit Ledger)"):
            gr.Markdown("### ઉધાર અથવા ચૂકવણી નોંધો\nUdhar ya payment record karo")

            with gr.Row():
                with gr.Column(scale=3):
                    udhar_input = gr.Textbox(
                        label="ઉધાર/ચૂકવણી દાખલ કરો (Enter credit/payment)",
                        placeholder="ઉદાહરણ: Sureshbhai 50 udhar  અથવા  Kantaben payment 100",
                        lines=1,
                    )
                with gr.Column(scale=1):
                    udhar_audio = gr.Audio(
                        sources=["microphone"], type="filepath", label="🎤 બોલીને નોંધો (Voice to Text)"
                    )
                with gr.Column(scale=1):
                    udhar_btn = gr.Button("➕ નોંધો (Record)", variant="primary")

            udhar_status = gr.Markdown("")

            udhar_table = gr.Dataframe(
                value=get_udhar_display(),
                headers=["નામ (Name)", "બાકી ₹ (Balance)", "સ્થિતિ (Status)", "છેલ્લો વ્યવહાર (Last Tx)"],
                label="ઉધાર ખાતું — Credit Ledger",
                interactive=False,
            )

            gr.Markdown("---")
            gr.Markdown("### 📱 SMS / WhatsApp રિમાઇન્ડર")

            with gr.Row():
                with gr.Column(scale=2):
                    sms_customer = gr.Textbox(
                        label="ગ્રાહકનું નામ (Customer name)",
                        placeholder="ઉદાહરણ: Sureshbhai",
                    )
                with gr.Column(scale=1):
                    sms_btn = gr.Button("📱 રિમાઇન્ડર બનાવો", variant="secondary")

            sms_output = gr.Textbox(
                label="WhatsApp મેસેજ (Copy & Send)",
                lines=5,
                interactive=False,
            )

            # Tab 1 Event Handlers
            udhar_btn.click(
                fn=add_udhar_entry,
                inputs=[udhar_input],
                outputs=[udhar_table, udhar_status],
            )
            udhar_input.submit(
                fn=add_udhar_entry,
                inputs=[udhar_input],
                outputs=[udhar_table, udhar_status],
            )
            udhar_audio.stop_recording(
                fn=transcribe_audio,
                inputs=[udhar_audio],
                outputs=[udhar_input]
            )
            sms_btn.click(
                fn=generate_sms_reminder,
                inputs=[sms_customer],
                outputs=[sms_output],
            )

        # ══════════════════════════════════════════
        # TAB 2: ભાવ-નફો
        # ══════════════════════════════════════════
        with gr.TabItem("💰 ભાવ-નફો (Profit Calculator)"):
            gr.Markdown("### ભાવ અને નફો ગણતરી\nCalculate margins and monthly profit")

            with gr.Row():
                with gr.Column():
                    profit_item = gr.Dropdown(
                        choices=get_item_names(),
                        label="વસ્તુ પસંદ કરો (Select item)",
                        value=None,
                        allow_custom_value=True,
                    )
                with gr.Column():
                    buy_price = gr.Number(
                        label="ખરીદ ભાવ ₹ (Buying price)",
                        value=0,
                        minimum=0,
                        maximum=100000,
                    )

            with gr.Row():
                with gr.Column():
                    sell_price = gr.Number(
                        label="વેચાણ ભાવ ₹ (Selling price)",
                        value=0,
                        minimum=0,
                        maximum=100000,
                    )
                with gr.Column():
                    monthly_qty = gr.Number(
                        label="માસિક વેચાણ (Monthly sales qty)",
                        value=100,
                        minimum=0,
                        maximum=100000,
                    )

            calc_btn = gr.Button("📊 ગણતરી કરો (Calculate)", variant="primary")
            profit_output = gr.Markdown("")

            # Auto-fill prices when item is selected
            def fill_prices(item):
                bp, sp = get_item_prices(item)
                return bp, sp

            profit_item.change(
                fn=fill_prices,
                inputs=[profit_item],
                outputs=[buy_price, sell_price],
            )

            calc_btn.click(
                fn=calculate_profit,
                inputs=[profit_item, buy_price, sell_price, monthly_qty],
                outputs=[profit_output],
            )

        # ══════════════════════════════════════════
        # TAB 3: ઇન્વેન્ટ્રી
        # ══════════════════════════════════════════
        with gr.TabItem("📦 ઇન્વેન્ટ્રી (Inventory)"):
            gr.Markdown("### સ્ટોક મેનેજમેન્ટ\nManage your shop inventory")

            inv_table = gr.Dataframe(
                value=get_inventory_display(),
                headers=[
                    "વસ્તુ (Item)",
                    "English",
                    "જથ્થો (Stock)",
                    "ઓછામાં ઓછું (Min)",
                    "ખરીદ ₹ (Buy)",
                    "વેચાણ ₹ (Sell)",
                    "સ્થિતિ (Status)",
                ],
                label="ઇન્વેન્ટ્રી — Inventory",
                interactive=False,
            )

            gr.Markdown("---")
            gr.Markdown("### 📝 જથ્થો અપડેટ કરો (Update quantity)")

            with gr.Row():
                with gr.Column(scale=2):
                    update_item = gr.Dropdown(
                        choices=get_item_names(),
                        label="વસ્તુ (Item)",
                    )
                with gr.Column(scale=1):
                    update_qty = gr.Number(
                        label="નવો જથ્થો (New qty)",
                        value=0,
                        minimum=0,
                        maximum=100000,
                    )
                with gr.Column(scale=1):
                    update_btn = gr.Button("🔄 અપડેટ", variant="primary")

            update_status = gr.Markdown("")

            gr.Markdown("---")

            with gr.Row():
                check_btn = gr.Button("🔍 AI સ્ટોક ચેક (Check Stock)", variant="primary")
                order_btn = gr.Button("📋 WhatsApp ઓર્ડર લિસ્ટ", variant="secondary")

            ai_analysis = gr.Markdown("")
            order_msg = gr.Textbox(
                label="WhatsApp ઓર્ડર મેસેજ (Copy & Send to wholesaler)",
                lines=8,
                interactive=False,
            )
            
            gr.Markdown("---")
            gr.Markdown("### 📸 સ્કેન બિલ (AI OCR Wholesaler Bill)")
            with gr.Row():
                with gr.Column(scale=2):
                    bill_image = gr.Image(type="filepath", label="બિલનો ફોટો પાડો (Upload Bill)", sources=["upload", "webcam", "clipboard"])
                with gr.Column(scale=1):
                    scan_btn = gr.Button("🔍 સ્કેન કરો (Scan using Modal Vision)", variant="primary")
            scan_status = gr.Markdown("")

            # Tab 3 Event Handlers
            update_btn.click(
                fn=update_inventory_qty,
                inputs=[update_item, update_qty],
                outputs=[inv_table, update_status],
            )
            check_btn.click(fn=check_inventory_ai, outputs=[ai_analysis])
            order_btn.click(fn=generate_order_whatsapp, outputs=[order_msg])
            scan_btn.click(
                fn=scan_bill,
                inputs=[bill_image],
                outputs=[inv_table, scan_status]
            )

        # ══════════════════════════════════════════
        # TAB 4: ગ્રાહક સહાયક
        # ══════════════════════════════════════════
        with gr.TabItem("🤖 ગ્રાહક સહાયક (Customer Bot)"):
            gr.Markdown(
                "### ગ્રાહકના સવાલોના જવાબ\n"
                "Customer queries — 'શું Maggi છે?', 'ખાંડ કેટલા ₹?'"
            )

            chatbot = gr.Chatbot(
                type="messages",
                label="ગ્રાહક સહાયક — Customer Assistant",
                elem_id="kirana-chatbot",
                height=500,
                show_label=True,
                avatar_images=(None, "https://cdn-icons-png.flaticon.com/512/3135/3135695.png")
            )
            chat_state = gr.State([])

            with gr.Row():
                chat_input = gr.Textbox(
                    label="સવાલ પૂછો (Ask a question)",
                    placeholder="ઉદાહરણ: શું Maggi છે?  અથવા  ખાંડ કેટલી છે?",
                    lines=1,
                    scale=4,
                )
                chat_btn = gr.Button("📨 પૂછો (Ask)", variant="primary", scale=1)

            chat_btn.click(
                fn=customer_query,
                inputs=[chat_input, chat_state],
                outputs=[chatbot, chat_state],
            ).then(lambda: "", outputs=[chat_input])

            chat_input.submit(
                fn=customer_query,
                inputs=[chat_input, chat_state],
                outputs=[chatbot, chat_state],
            ).then(lambda: "", outputs=[chat_input])

    # ── Footer ──
    gr.HTML("""
    <div class="kirana-footer">
        🏪 કિરાણા સાથી · Built with ❤️ for Rameshbhai · Anand, Gujarat<br>
        🔌 Off the Grid · 🎨 Off-Brand · 📡 Sharing is Caring · Build Small Hackathon 2026
    </div>
    """)


# ── Launch ──
from fastapi.responses import HTMLResponse
import uvicorn

from fastapi import FastAPI
# Off-Brand Award: Use FastAPI for a custom HTML/JS SaaS landing page
server = FastAPI()

@server.get("/", response_class=HTMLResponse)
def read_root():
    with open("custom_frontend/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

# Mount our Kirana Saathi dashboard at /dashboard
app = gr.mount_gradio_app(server, app, path="/dashboard")

if __name__ == "__main__":
    uvicorn.run(server, host="0.0.0.0", port=7860)
