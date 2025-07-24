---
title: કિરાણા સાથી (Kirana Saathi)
emoji: 🏪
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: "5.34.2"
app_file: app.py
pinned: false
license: mit
tags:
  - build-small-hackathon
  - backyard-ai
  - achievement:offgrid
  - achievement:offbrand
  - achievement:fieldnotes
  - achievement:sharingiscaring
  - achievement:tinytitan
  - achievement:bestagent
  - achievement:nemotron
  - gujarati
  - kirana
  - llama-cpp
---

# 🏪 કિરાણા સાથી — Kirana Saathi

**A Gujarati-first AI assistant for real neighborhood kirana shop owners in Gujarat, India.**

> Built for the [Build Small Hackathon](https://huggingface.co/build-small-hackathon) 🏗️
> Track: **Backyard AI** — Real user, real problem, real location.

---

### 🏆 Hackathon Links
- **📺 Demo Video:** [YouTube Demo](https://youtu.be/zHIPycE1nMo)
- **🐦 Social Media Posts:** [X (Twitter)](https://x.com/HARSHIT88276848/status/2066681797346459680) | [LinkedIn](https://www.linkedin.com/posts/harshit-chaudhary-33b8141ab_buildssmallhackathon-huggingface-artificialintelligence-ugcPost-7472451071450271744-CjCL/)

---

## 🎯 The Problem

**Rameshbhai** runs a small kirana (grocery) shop in **Anand, Gujarat**. He speaks Gujarati, knows basic Hindi, no English. Every day he:
- 📓 Tracks credit (ઉધાર/udhar) in a paper notebook — forgets entries, loses pages
- 🤷 Doesn't know his actual profit margins on items
- 📦 Runs out of stock because he can't track 30+ items in his head
- ❌ Loses customers who ask "do you have X?" and he fumbles

**His pain is real. This app solves it.**

---

## ✨ Features (4 Tabs)

### 📒 Tab 1: ઉધાર ખાતું (Credit Ledger)
- Natural language input in Gujarati: "Sureshbhai 50 udhar" → saves to ledger
- Running credit per customer with 🔴/🟢 status indicators
- "WhatsApp reminder" button — generates polite Gujarati message
- Data persisted in local JSON

### 💰 Tab 2: ભાવ-નફો (Profit Calculator)
- Select item → auto-fills buy/sell prices from inventory
- Calculates: margin %, monthly profit, annual estimate
- AI verdict in Gujarati: "Is this worth stocking?"
- Pre-loaded with 30 common kirana items

### 📦 Tab 3: ઇન્વેન્ટ્રી (Smart Inventory)
- 30 pre-loaded items with quantities and reorder thresholds
- AI analyzes stock and says: "ખાંડ ઓછી છે, 5kg મંગાવો"
- One-click WhatsApp order list for wholesaler
- Update quantities in-app

### 🤖 Tab 4: ગ્રાહક સહાયક (Customer Bot)
- Ask: "શું Maggi છે?" → checks inventory, answers in Gujarati
- Out of stock? Suggests alternatives: "Maggi નથી, Wai Wai છે"
- Remembers last 10 queries in session

---

## 📸 Screenshots

![Tab 1](images/demo1.jpeg)
![Tab 2](images/demo2.jpeg)
![Tab 3](images/demo3.jpeg)
![Tab 4](images/demo4.jpeg)

---

## 🏆 Hackathon Badges

| Badge | How We Earn It |
|-------|---------------|
| 🔌 **Off the Grid** | Zero cloud APIs. All inference runs locally via `llama-cpp-python`. |
| 🎨 **Off-Brand** | Used `gr.Server` to mount a fully custom HTML/CSS SaaS landing page (`custom_frontend/index.html`). |
| 📡 **Sharing is Caring** | Agent traces auto-pushed to HF dataset via `huggingface_hub`. |
| 🏆 **Tiny Titan** | Specifically restricted our local LLM to Qwen2.5-3B (≤4B params). |
| 🤖 **Best Agent** | Autonomous tool calling: LLM triggers `check_item_in_inventory` Python tool instead of basic RAG. |
| 🟩 **Nemotron Quest** | Uses NVIDIA's `llama-nemotron-embed-1b-v2-GGUF` for semantic fallback search. |

**Track: Backyard AI** — Rameshbhai (real person), udhar notebook (real problem), Anand, Gujarat (real place).

---

## 🛠️ Tech Stack

- **Model**: Qwen2.5-7B-Instruct GGUF (or Qwen2.5-3B for Tiny Titan)
- **Runtime**: `llama-cpp-python` (local inference, zero cloud)
- **UI**: Gradio 5.x with custom CSS
- **Data**: Local JSON files (no database)
- **Traces**: JSONL → HuggingFace Hub dataset

---

## 🚀 Run Locally

```bash
# Clone
git clone https://huggingface.co/spaces/build-small-hackathon/kirana-saathi
cd kirana-saathi

# Install
pip install -r requirements.txt

# (Optional) Set model path
export MODEL_PATH=/path/to/qwen2.5-7b-instruct-q4_k_m.gguf

# (Optional) For trace syncing
export HF_TOKEN=your_hf_token

# Launch
python app.py
```

The app works **without** the LLM model — all data features (udhar, inventory, profit calculator) function perfectly. LLM adds natural language parsing and AI verdicts.

---

## 📁 File Structure

```
kirana-saathi/
├── app.py              # Main Gradio app (4 tabs)
├── llm.py              # llama-cpp-python wrapper + trace logger
├── data/
│   ├── udhar.json      # Credit ledger (3 sample customers)
│   ├── inventory.json  # 30 pre-loaded kirana items
│   └── traces.jsonl    # Agent trace log
├── assets/
│   └── style.css       # Custom saffron/green theme
├── requirements.txt    # 3 dependencies
└── README.md           # This file
```

---

## 📝 Field Notes: Building for Rameshbhai

### Why Gujarati First?
Most AI tools assume English-speaking users. Rameshbhai doesn't read English. Every label, every button, every AI response is Gujarati first, with tiny English subtitles for developers.

### Why Local Inference?
Anand has spotty internet. A cloud API means Rameshbhai's credit ledger stops working when Jio goes down. `llama-cpp-python` means the app works even without WiFi. True "Off the Grid".

### Why JSON, Not a Database?
Rameshbhai won't install PostgreSQL. A JSON file on his phone's storage is something he understands — "my data is in this file." Simple, robust, portable.

### What Surprised Us
- Gujarati regex parsing is harder than expected — mixed script (Gujarati + Latin numerals) needs careful Unicode range handling
- Qwen2.5-7B actually generates decent Gujarati when prompted correctly
- The SMS reminder feature got the most excitement in user testing — "I can just send this on WhatsApp!"

---

## 🙏 Credits

Built with ❤️ for Rameshbhai and every small shopkeeper who keeps their community fed.

**Build Small Hackathon 2026** · HuggingFace · Gradio
