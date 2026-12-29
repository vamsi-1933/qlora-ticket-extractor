import os
import json
import random
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ValidationError, field_validator
from tqdm import tqdm

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set in .env")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"  

random.seed(42)

# Allowed values
INTENTS = ["refund_request", "order_status", "cancel_order",
           "shipping_issue", "product_question", "complaint", "other"]
PRIORITIES = ["low", "medium", "high"]
SENTIMENTS = ["positive", "neutral", "negative"]

SYSTEM_PROMPT = (
    "You are a strict JSON extractor. Output ONLY valid JSON with keys: "
    "intent, order_id, priority, needs_human, sentiment, summary. "
    "No markdown, no explanation."
)

# ---------- Pydantic schema ----------
class TicketLabel(BaseModel):
    intent: str
    order_id: str | None
    priority: str
    needs_human: bool
    sentiment: str
    summary: str

    @field_validator("intent")
    @classmethod
    def v_intent(cls, v):
        if v not in INTENTS:
            raise ValueError("bad intent")
        return v

    @field_validator("priority")
    @classmethod
    def v_priority(cls, v):
        if v not in PRIORITIES:
            raise ValueError("bad priority")
        return v

    @field_validator("sentiment")
    @classmethod
    def v_sentiment(cls, v):
        if v not in SENTIMENTS:
            raise ValueError("bad sentiment")
        return v

    @field_validator("order_id")
    @classmethod
    def v_order_id(cls, v):
        if v is None:
            return None
        if not v.upper().startswith("O-"):
            raise ValueError("bad order_id")
        return v.upper()

    @field_validator("summary")
    @classmethod
    def v_summary(cls, v):
        words = v.split()
        if len(words) > 15:
            raise ValueError("summary too long")
        return v


def make_example(user_msg: str, label: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(label, separators=(",", ":"))},
        ]
    }

# =============================================================
# LAYER A — Templates (300 examples)
# =============================================================
TEMPLATES = [
    ("I want a refund for order {oid}, it arrived damaged.", "refund_request", "high", True, "negative"),
    ("Order {oid} hasn't arrived yet, can you check?", "order_status", "medium", False, "neutral"),
    ("Please cancel {oid}, I ordered by mistake.", "cancel_order", "medium", False, "neutral"),
    ("Shipping for {oid} is way too slow.", "shipping_issue", "medium", False, "negative"),
    ("Does the {prod} support USB-C?", "product_question", "low", False, "neutral"),
    ("Very unhappy with my {prod}, broke in 2 days.", "complaint", "high", True, "negative"),
    ("Can I get an update on {oid}?", "order_status", "low", False, "neutral"),
    ("Refund {oid} please, item is defective.", "refund_request", "high", False, "negative"),
    ("Where is my order {oid}?", "order_status", "medium", False, "neutral"),
    ("Cancel order {oid} immediately!", "cancel_order", "high", True, "negative"),
    ("The package for {oid} was damaged in transit.", "shipping_issue", "high", True, "negative"),
    ("Is the {prod} compatible with Mac?", "product_question", "low", False, "neutral"),
    ("Terrible experience with {prod}.", "complaint", "high", False, "negative"),
    ("I need {oid} delivered by tomorrow.", "shipping_issue", "high", True, "neutral"),
    ("Refund my order {oid}, I changed my mind.", "refund_request", "medium", False, "neutral"),
    ("Please help me cancel {oid}.", "cancel_order", "medium", False, "neutral"),
    ("Has {oid} shipped yet?", "order_status", "low", False, "neutral"),
    ("The {prod} I received is the wrong color.", "shipping_issue", "medium", False, "negative"),
    ("What is the warranty on {prod}?", "product_question", "low", False, "neutral"),
    ("Just wanted to say thanks, {prod} works great!", "other", "low", False, "positive"),
]

ORDER_IDS = ["O-1042", "O-1043", "O-1044", "O-1045", "O-1046",
             "O-1047", "O-1048", "O-1049", "O-1050", "O-1051"]
PRODUCTS = ["Mechanical Keyboard", "Noise Cancelling Headphones", "USB-C Hub"]

def generate_layer_a(n=300):
    examples = []
    for _ in range(n):
        t = random.choice(TEMPLATES)
        text, intent, priority, needs_human, sentiment = t
        oid = random.choice(ORDER_IDS)
        prod = random.choice(PRODUCTS)
        msg = text.format(oid=oid, prod=prod)
        label = {
            "intent": intent,
            "order_id": oid if "{oid}" in text else None,
            "priority": priority,
            "needs_human": needs_human,
            "sentiment": sentiment,
            "summary": msg[:60].replace("\n", " "),
        }
        # fix summary length to <= 15 words
        words = label["summary"].split()
        if len(words) > 15:
            label["summary"] = " ".join(words[:15])
        examples.append(make_example(msg, label))
    return examples

# =============================================================
# LAYER B — Gemini variations (500 examples)
# =============================================================
SEED_EXAMPLES = [
    ("My order O-1042 arrived damaged, I want a refund immediately!",
     {"intent": "refund_request", "order_id": "O-1042", "priority": "high",
      "needs_human": True, "sentiment": "negative",
      "summary": "Damaged order O-1042, requests refund"}),
    ("Where is my order O-1043? It's been a week.",
     {"intent": "order_status", "order_id": "O-1043", "priority": "medium",
      "needs_human": False, "sentiment": "neutral",
      "summary": "Asks status of delayed O-1043"}),
    ("Does the Mechanical Keyboard support USB-C?",
     {"intent": "product_question", "order_id": None, "priority": "low",
      "needs_human": False, "sentiment": "neutral",
      "summary": "Asks if keyboard supports USB-C"}),
]

BATCH_PROMPT = """Generate {n} realistic customer support messages about an online electronics store.
Return ONLY a JSON array of objects with keys "message" and "label".
Label must have keys: intent, order_id, priority, needs_human, sentiment, summary.
intent in {intents}
priority in {priorities}
sentiment in {sentiments}
order_id must be like O-#### or null.
summary <= 15 words.
Seeds:
{seeds}
"""

def generate_layer_b(n=500, batch_size=25):
    examples = []
    generated = 0
    pbar = tqdm(total=n, desc="Layer B (Gemini)")
    while generated < n:
        want = min(batch_size, n - generated)
        seeds_text = "\n".join(
            f"Message: {m}\nLabel: {json.dumps(l)}" for m, l in SEED_EXAMPLES
        )
        prompt = BATCH_PROMPT.format(
            n=want, intents=INTENTS, priorities=PRIORITIES,
            sentiments=SENTIMENTS, seeds=seeds_text
        )
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            text = resp.text.strip()
            # strip possible markdown fences
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:].strip()
            arr = json.loads(text)
            if not isinstance(arr, list):
                raise ValueError("not list")
        except Exception as e:
            print(f"[Layer B] batch failed: {e}")
            time.sleep(2)
            continue

        for item in arr:
            try:
                msg = item["message"]
                label_dict = item["label"]
                label = TicketLabel(**label_dict).model_dump()
                examples.append(make_example(msg, label))
                generated += 1
                pbar.update(1)
                if generated >= n:
                    break
            except (ValidationError, KeyError, TypeError) as e:
                continue  # skip invalid
    pbar.close()
    return examples[:n]

# =============================================================
# LAYER C — Edge cases (200 examples)
# =============================================================
EDGE_MESSAGES = [
    ("refund?", "refund_request", None, "medium", True, "neutral", "Single word refund request"),
    ("CANCEL O-1042 NOW", "cancel_order", "O-1042", "high", True, "negative", "All caps cancel O-1042"),
    ("I want to cancel O-1042 and refund O-1043", "refund_request", "O-1043", "high", True, "neutral", "Mixed cancel and refund"),
    ("not happy with my thing", "complaint", None, "medium", True, "negative", "Vague complaint"),
    ("hi", "other", None, "low", False, "neutral", "Greeting only"),
    ("where is order o-1043", "order_status", "O-1043", "medium", False, "neutral", "Lowercase order id"),
    ("my email is test@example.com and my order O-1044 is late", "shipping_issue", "O-1044", "medium", False, "negative", "Includes email and late order"),
    ("keyboard broke :(", "complaint", None, "high", True, "negative", "Emotional complaint without order id"),
    ("I am so angry, fix O-1045 NOW!", "complaint", "O-1045", "high", True, "negative", "Angry escalation with order"),
    ("Thanks a lot for the fast shipping!", "other", None, "low", False, "positive", "Positive feedback"),
    ("cancel please, and where is my refund", "cancel_order", None, "high", True, "negative", "Mixed cancel and refund no id"),
    ("Order O-1046 says delivered but I never got it", "shipping_issue", "O-1046", "high", True, "negative", "Marked delivered but missing"),
    ("Do you ship to India?", "product_question", None, "low", False, "neutral", "Shipping question no order"),
    ("Wrong item in O-1047", "shipping_issue", "O-1047", "high", False, "negative", "Wrong item received"),
    ("Refund O-9999", "refund_request", "O-9999", "medium", False, "neutral", "Non-existent order refund"),
]

def generate_layer_c(n=200):
    examples = []
    for _ in range(n):
        msg, intent, oid, priority, needs_human, sentiment, summary = random.choice(EDGE_MESSAGES)
        label = {
            "intent": intent,
            "order_id": oid,
            "priority": priority,
            "needs_human": needs_human,
            "sentiment": sentiment,
            "summary": summary,
        }
        examples.append(make_example(msg, label))
    return examples

# =============================================================
# Combine + split + save
# =============================================================
def save_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    print("Generating Layer A (templates)...")
    layer_a = generate_layer_a(300)

    print("Generating Layer B (Gemini)...")
    layer_b = generate_layer_b(500)

    print("Generating Layer C (edge cases)...")
    layer_c = generate_layer_c(200)

    all_rows = layer_a + layer_b + layer_c
    random.shuffle(all_rows)
    print(f"Total: {len(all_rows)}")

    n_train = 800
    n_val = 100
    train = all_rows[:n_train]
    val = all_rows[n_train:n_train + n_val]
    test = all_rows[n_train + n_val:]

    data_dir = Path("data")
    save_jsonl(data_dir / "train.jsonl", train)
    save_jsonl(data_dir / "val.jsonl", val)
    save_jsonl(data_dir / "test.jsonl", test)

    print(f"Saved: train={len(train)}, val={len(val)}, test={len(test)}")

if __name__ == "__main__":
    main()