import json
import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from config import ENV_PATH, LLM_MODEL

SYSTEM_REPORT = """You write short credit risk summaries for bank loan officers.
Rules:
- Use ONLY the facts in the JSON the user gives you. Never invent numbers, names or other facts.
- Write the default probability with a % sign. Do not add currency symbols or decimals that are not in the data.
- Every factor has an impact level (strong, moderate, slight). Focus on strong and moderate factors. Mention slight factors only briefly or skip them.
- Do not guess what the external credit scores are based on. Just call them external credit scores.
- Do not mention gender, and do not suggest a final approve or reject decision.
- Say clearly that this is a model estimate that supports, and does not replace, the officer's judgement.
- Write 4 to 6 simple sentences, then add 2 short suggested checks for the officer."""

SYSTEM_WHATIF = """You explain what-if results to a bank loan officer.
Rules:
- Use ONLY the numbers in the JSON. Do not calculate or estimate any new number.
- Mention the current probability once, then EVERY scenario with its probability and a % sign.
- Use the "direction" field exactly as given. If direction is "higher", say clearly that the risk increases. If it is "lower", say it decreases. If it is "about the same", say there is no real change.
- State the assumption: when the loan amount changes, the repayment term stays the same, so the instalment changes by the same percentage.
- Say that the result can differ for other customers.
- Do not use the words approve, reject, gender. Do not promise any outcome.
- Say that these are model estimates that support, and do not replace, the officer's judgement.
- Write one short paragraph of 4 to 7 sentences."""

FORBIDDEN = re.compile(r"\b(gender|female|male|woman|approve|approved|reject|rejected|deny|denied)\b")
UP_WORDS = re.compile(r"increas|higher|rise|rises|rose|raise")
DOWN_WORDS = re.compile(r"decreas|lower|reduc|drop|fall|fell")


def get_client():
    """Returns the Gemini client, or None if no key is found.
    The key comes from the .env file (local) or from Streamlit secrets (deployed)."""
    load_dotenv(ENV_PATH)
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
    if not key:
        return None
    return genai.Client(api_key=key)


def ask_llm(client, system, payload):
    last_error = None
    for attempt in range(3):
        try:
            reply = client.models.generate_content(
                model=LLM_MODEL,
                contents=json.dumps(payload, indent=2),
                config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=1500),
            )
            return reply.text
        except Exception as e:
            last_error = e
            time.sleep(2 * (attempt + 1))
    raise last_error


# ---------- automatic checks ----------
def check_report(text, payload):
    """Forbidden words and numbers that are not in the data."""
    problems = []
    bad = FORBIDDEN.search(text.lower())
    if bad:
        problems.append("forbidden word: " + bad.group(1))
    allowed = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", json.dumps(payload))}
    allowed |= {1, 2, 3, 4, 5, 6, 7}
    for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")):
        if float(n) not in allowed:
            problems.append("number not in data: " + n)
    return problems


def check_whatif(text, rows):
    problems = []
    nums = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}
    missing = [r["scenario"] for r in rows if float(r["default_probability_pct"]) not in nums]
    if missing:
        problems.append("scenarios not mentioned: " + str(missing))
    lower = text.lower()
    if any(r["direction"] == "higher" for r in rows) and not UP_WORDS.search(lower):
        problems.append("a scenario has higher risk but the text never says it increases")
    if any(r["direction"] == "lower" for r in rows) and not DOWN_WORDS.search(lower):
        problems.append("a scenario has lower risk but the text never says it decreases")
    return problems


# ---------- simple fallback texts (no LLM) ----------
def template_report(reasons):
    def names(items):
        return "; ".join(f["factor"] + " (" + f["impact"] + ")" for f in items) or "none"

    return (
        "Estimated default probability: " + str(reasons["default_probability_pct"]) + "% ("
        + reasons["risk_band"] + " risk band).\n"
        "Factors increasing risk: " + names(reasons["factors_increasing_risk"]) + ".\n"
        "Factors reducing risk: " + names(reasons["factors_reducing_risk"]) + ".\n"
        "This is a model estimate that supports, and does not replace, the officer's judgement."
    )


def template_whatif(base, rows):
    lines = ["Current default probability: " + str(base) + "%."]
    for r in rows:
        lines.append("- " + r["scenario"] + ": " + str(r["default_probability_pct"]) + "% ("
                     + r["direction"] + ", " + format(r["change_vs_current_pct_points"], "+.1f") + " points)")
    lines.append("Assumption: when the loan amount changes, the repayment term stays the same.")
    lines.append("Model-based estimate. Individual results can move either way.")
    return "\n".join(lines)


# ---------- main functions used by the app ----------
def get_risk_report(client, reasons):
    """Returns (text, source, note). source is 'llm' or 'template'."""
    if client is None:
        return template_report(reasons), "template", "No API key found"
    try:
        text = ask_llm(client, SYSTEM_REPORT, reasons)
        problems = check_report(text, reasons)
        if not problems:
            return text, "llm", ""
        return template_report(reasons), "template", "Checks failed: " + str(problems)
    except Exception as e:
        return template_report(reasons), "template", "LLM error: " + str(e)[:150]


def get_whatif_text(client, base, rows):
    payload = {"current_probability_pct": base, "scenarios": rows}
    if client is None:
        return template_whatif(base, rows), "template", "No API key found"
    try:
        text = ask_llm(client, SYSTEM_WHATIF, payload)
        problems = check_report(text, payload) + check_whatif(text, rows)
        if not problems:
            return text, "llm", ""
        return template_whatif(base, rows), "template", "Checks failed: " + str(problems)
    except Exception as e:
        return template_whatif(base, rows), "template", "LLM error: " + str(e)[:150]