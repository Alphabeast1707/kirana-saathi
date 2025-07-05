import sys, os, json
os.environ.pop("MODEL_PATH", None)  # Ensure actual model loads
os.environ.pop("EMBED_MODEL_PATH", None)

from app import add_udhar_entry, customer_query, find_alternatives, llm, embedder
import logging

logging.basicConfig(level=logging.INFO)

print("==== 1. TESTING LLM LOADING ====")
print(f"LLM Loaded: {llm.is_loaded}")
print(f"Embedder Loaded: {embedder.model is not None}")

if llm.is_loaded:
    print("\n==== 2. TESTING UDHAR LLM FALLBACK ====")
    # A vague input that bypasses regex and hits the LLM
    vague_input = "Raju ne 500 rupiya aapo chhe" 
    print(f"Testing input: '{vague_input}'")
    table, msg = add_udhar_entry(vague_input)
    print(f"Result Msg: {msg}")

    print("\n==== 3. TESTING AGENT (TOOL CALLING) ====")
    history = []
    # An input that should trigger tool calling
    agent_query = "શું દુકાનમાં ગોળ (jaggery) છે?"
    print(f"Customer asks: '{agent_query}'")
    _, history = customer_query(agent_query, history)
    print("Agent Response:")
    for h in history:
        print(f"{h['role']}: {h['content']}")

if embedder.model is not None:
    print("\n==== 4. TESTING NEMOTRON SEMANTIC SEARCH ====")
    # Query for something vague that matches semantically
    semantic_query = "sweet biscuit"
    print(f"Searching alternatives for: '{semantic_query}'")
    alts = find_alternatives(semantic_query)
    print(f"Semantic matches found: {[a['name_en'] for a in alts] if alts else 'None'}")

