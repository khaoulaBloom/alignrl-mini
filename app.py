import re

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "./ppo-model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEADERS = {"User-Agent": "alignrl-mini-qa-bot/1.0 (educational project)"}

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()


def answer_from_wikipedia(question: str) -> str | None:
    search_url = "https://en.wikipedia.org/w/api.php"
    summary_url = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"

    q = question.strip()
    q_lower = q.lower()

    if q_lower.startswith("how "):
        return None

    m = re.search(r"capital of ([a-zA-Z ]+)", q_lower)
    if m:
        country = m.group(1).strip().title()
        try:
            summary_response = requests.get(
                summary_url.format(title=country),
                headers=HEADERS,
                timeout=5,
            )
            summary_response.raise_for_status()
            summary = summary_response.json().get("extract", "").strip()
            if summary:
                capital_match = re.search(
                    r"capital[^.]*?is\s+([A-Z][A-Za-z .'-]+?)(?:[.,])",
                    summary,
                    re.IGNORECASE,
                )
                if capital_match:
                    capital = capital_match.group(1).strip().rstrip(".")
                    return f"The capital of {country} is {capital}."
                sentences = re.split(r"(?<=[.!?])\s+", summary)
                return " ".join(sentences[:2]).strip()
        except Exception:
            pass

    clean_query = re.sub(
        r"\b(what|who|where|when|why|is|are|the|a|an|of|to|in|on|for)\b",
        " ",
        q_lower,
    )
    clean_query = re.sub(r"\s+", " ", clean_query).strip() or q

    try:
        search_response = requests.get(
            search_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_query,
                "format": "json",
            },
            headers=HEADERS,
            timeout=5,
        )
        search_response.raise_for_status()
        results = search_response.json().get("query", {}).get("search", [])
        if not results:
            return None

        title = results[0]["title"]
        summary_response = requests.get(
            summary_url.format(title=title),
            headers=HEADERS,
            timeout=5,
        )
        summary_response.raise_for_status()
        summary = summary_response.json().get("extract", "").strip()
        if not summary:
            return None

        sentences = re.split(r"(?<=[.!?])\s+", summary)
        short_summary = " ".join(sentences[:2]).strip()
        return short_summary or summary
    except Exception:
        return None


def answer_from_rules(question: str) -> str | None:
    q = question.lower()

    if "focus" in q or "stay focused" in q:
        return (
            "Use 25-minute focus blocks, remove phone distractions, keep one task at a time, "
            "and write the next small action before each block."
        )

    if "stress" in q:
        return (
            "Start with 3 slow breaths, break the problem into one small next step, "
            "and take a short walk or stretch before continuing."
        )

    if q.startswith("how "):
        return (
            "Try this pattern: define one clear goal, split it into small steps, "
            "work in short focused sessions, and review progress daily."
        )

    return None


def answer_from_model(question: str) -> str:
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    answer = text.split("Answer:", 1)[-1]
    answer = answer.split("Question:", 1)[0]
    answer = re.sub(r"[^\x20-\x7E]+", " ", answer)
    answer = re.sub(r"\s+", " ", answer).strip()
    if len(answer) < 8:
        return "I don't know. Please ask a clearer factual question."
    return answer


print("AlignRL Mini QA (type q to quit)")
print("-" * 40)

while True:
    question = input("You: ").strip()
    if question.lower() in {"q", "quit", "exit"}:
        break
    if not question:
        continue

    answer = answer_from_rules(question)
    source = "Assistant"
    if answer is None:
        answer = answer_from_wikipedia(question)
        source = "Wikipedia"
    if answer is None:
        answer = answer_from_model(question)
        source = "Model"

    print(f"\nAI ({source}): {answer}")
    print("-" * 40)
