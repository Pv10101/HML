"""Prompt construction for the causal subject-continuity experiments.

All questions share the same system prompt and the same text up to the question,
so every token before the question (including the target-subject token) has an
identical activation across questions under causal attention. This is what lets
read-time vs question-time interventions be compared.

The frame follows the team's zero-shot prompt (cs7651-event-segmentation-llama31/
scripts/pace_llama31_zeroshot.py) so the CharacterNew question is comparable with
their 8B results.
"""
from __future__ import annotations

SYSTEM = ("You are a precise cognitive-science annotator coding narrative clauses according to "
          "Zacks et al. (2009) Event Indexing criteria. Reply with only Yes or No.")

# polarity: +1 if "Yes" means shift, -1 if "Yes" means no shift, 0 for control questions.
QUESTIONS = {
    "diff": dict(dimension="Character", polarity=+1, text=(
        "Is the subject of the target clause a different person from the subject of the "
        "immediately preceding clause?")),
    "same": dict(dimension="Character", polarity=-1, text=(
        "Is the subject of the target clause the same person as the subject of the "
        "immediately preceding clause?")),
    # Team's exact CharacterNew definition (secondary outcome).
    "team": dict(dimension="CharacterNew", polarity=+1, text=(
        "Does the target clause shift focus to a different character (or introduce a new "
        "character/agent) compared to the immediately preceding clause?")),
    # Controls: answers do not depend on shift status.
    "mentioned": dict(dimension="Character", polarity=0, text=(
        "Is {other} mentioned in the narrative context?")),
    "tense": dict(dimension="Tense", polarity=0, text=(
        "Is the target clause written in the past tense?")),
}


# Few-shot worked examples (train constructions and train names only), one per 2x2 cell
# (label x target-mentioned-first). Each shows answers to BOTH subject questions so the
# example block is identical whatever question is asked afterwards.
FEWSHOT = [
    # shift, target second (canon)
    ("Ben stood with Lisa by Lisa's bike.", "Lisa found a pen.", "Yes", "No"),
    # no shift, target first (canon)
    ("Joe followed Anna into Anna's garage.", "Joe dropped a key.", "No", "Yes"),
    # shift, target first (flip)
    ("Against Tom, Emma played chess at Tom's club.", "Tom hummed a song.", "Yes", "No"),
    # no shift, target second (flip)
    ("With Jack, Fred danced at Fred's party.", "Fred clapped.", "No", "Yes"),
]


def fewshot_block() -> str:
    lines = ["Worked examples:"]
    for k, (ctx, tgt, a_diff, a_same) in enumerate(FEWSHOT, 1):
        lines.append(f"Example {k}. Context: \"{ctx}\" Target clause: \"{tgt}\"\n"
                     f"  Is the subject of the target clause a different person from the subject of the "
                     f"immediately preceding clause? {a_diff}\n"
                     f"  Is the subject of the target clause the same person as the subject of the "
                     f"immediately preceding clause? {a_same}")
    return "\n".join(lines) + "\n\nNow the item to answer.\n\n"


def context_text(row) -> str:
    setup = row.get("setup", "") if hasattr(row, "get") else ""
    setup = setup if isinstance(setup, str) else ""
    return (setup + " " + row["prior"]).strip()


def user_message(row, qkey: str, fewshot: bool = False) -> str:
    q = QUESTIONS[qkey]
    return ((fewshot_block() if fewshot else "") +
            f"Narrative context so far:\n\"{context_text(row)}\"\n\n"
            f"Target clause (the very next clause):\n\"{row['target']}\"\n\n"
            f"Situation dimension: {q['dimension']}\n"
            f"Question: {q['text'].format(other=row['other'])}\n"
            f"Answer with a single word: Yes or No.")


def build_prompt(tok, row, qkey: str, fewshot: bool = False) -> str:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row, qkey, fewshot)}]
    # Llama 3.x templates insert "Today Date"; pin it so prompts don't change by run day.
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   date_string="26 Jul 2024")
