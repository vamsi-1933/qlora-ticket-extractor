import os
import json
import time
from tqdm import tqdm
from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "You are a strict JSON extractor. Output ONLY valid JSON with keys: "
    "intent, order_id, priority, needs_human, sentiment, summary. "
    "No markdown, no explanation."
)

MAX_SAMPLES = 30         # subset for API comparison
SLEEP_BETWEEN = 4.5      # ~13 requests/min, under 15 RPM free tier
MAX_RETRIES = 6


def parse_json_safe(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        return json.loads(text)
    except Exception:
        return None


def is_transient(err_msg: str) -> bool:
    err_msg = err_msg.upper()
    return any(k in err_msg for k in ["429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "TIMEOUT"])


def gemini_predict(user_msg: str) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=f"{SYSTEM_PROMPT}\n\nCustomer message:\n{user_msg}",
            )
            return (resp.text or "").strip()
        except Exception as e:
            msg = str(e)
            if is_transient(msg):
                wait = 20 * attempt  # 20s, 40s, 60s...
                print(f"[Transient {attempt}/{MAX_RETRIES}] {msg[:80]}... waiting {wait}s")
                time.sleep(wait)
            else:
                print(f"[Non-transient error] {msg}")
                return ""
    return ""


def main():
    with open("data/test.jsonl", encoding="utf-8") as f:
        tests = [json.loads(l) for l in f]
    tests = tests[:MAX_SAMPLES]

    valid_api = 0
    parse_fail_api = 0
    exact_api = 0
    field_hits_api = {
        k: 0 for k in ["intent", "order_id", "priority", "needs_human", "sentiment", "summary"]
    }
    latencies = []

    for t in tqdm(tests):
        user_msg = t["messages"][1]["content"]
        gold = json.loads(t["messages"][2]["content"])

        start = time.perf_counter()
        pred_text = gemini_predict(user_msg)
        latencies.append((time.perf_counter() - start) * 1000)

        time.sleep(SLEEP_BETWEEN)

        pred = parse_json_safe(pred_text)
        if pred is None:
            parse_fail_api += 1
            continue
        valid_api += 1

        all_ok = True
        for k in field_hits_api:
            pv = pred.get(k)
            gv = gold.get(k)
            if k == "summary":
                pw = set(str(pv).lower().split())
                gw = set(str(gv).lower().split())
                ok = len(pw & gw) / max(1, len(gw)) >= 0.5
            elif k == "order_id":
                ok = (str(pv).upper() if pv else None) == (str(gv).upper() if gv else None)
            else:
                ok = pv == gv
            if ok:
                field_hits_api[k] += 1
            else:
                all_ok = False

        if all_ok:
            exact_api += 1

    total = len(tests)
    print(f"\n=== Gemini API ({MODEL_NAME}) on {total} test examples ===")
    print(f"Parse failures: {parse_fail_api}")
    print(f"Valid JSON rate: {valid_api / total * 100:.1f}%")
    print(f"Exact all-fields match: {exact_api / total * 100:.1f}%")
    for k, v in field_hits_api.items():
        print(f"  {k:12s}: {v / total * 100:.1f}%")
    print(f"Avg latency: {sum(latencies) / len(latencies):.1f} ms")


if __name__ == "__main__":
    main()