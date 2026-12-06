import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieve import retrieve


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "processed" / "questions.json"

RESULTS_FILE = (
    BASE_DIR / "results" / "experiment_results_baseline.json"
)

INTERACTIVE_RESULTS_FILE = (
    BASE_DIR / "results" / "experiment_results_interactive.json"
)

EXPERT_FILE = (
    BASE_DIR / "results" / "expert_evaluation_template.json"
)


# Load environment variables
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env file")


# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


# Direct-answer baseline prompt
SYSTEM_PROMPT = """
You are an agricultural advisory assistant specializing in rice cultivation
in Bangladesh.

Your task is to answer farmers' agricultural questions directly.

Instructions:

1. Use only the retrieved passages as agricultural evidence.
2. Never use external knowledge or unsupported assumptions.
3. Always write the farmer-facing response in Bangla.
4. Cite the passage IDs supporting your response.
5. Do not ask clarification questions.
6. Do not invent symptoms, dates, measurements, quantities, or conditions.
7. If the retrieved passages do not contain sufficient evidence,
   return insufficient instead of guessing.
8. Give a direct answer only when the supplied evidence is sufficient.

Return ONLY valid JSON in this format:

For a direct answer:
{
    "action": "answer",
    "message": "বাংলায় কৃষি পরামর্শ",
    "source_ids": ["P001"]
}

For insufficient evidence:
{
    "action": "insufficient",
    "message": "প্রদত্ত তথ্যের ভিত্তিতে নির্ভরযোগ্য পরামর্শ দেওয়া সম্ভব নয়।",
    "source_ids": ["P001"]
}

The action must be one of:
answer, insufficient.

The message must always be in Bangla.
The source_ids must contain only IDs of supplied retrieved passages.
"""


def prepare_context(retrieved_passages):

    context = ""

    for passage in retrieved_passages:
        context += f"""
Passage ID: {passage['passage_id']}
Document ID: {passage['document_id']}
Page Number: {passage['page_number']}

Text:
{passage['text']}

-------------------------
"""

    return context


def call_gemini(prompt):

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    try:
        result = json.loads(response.text)

        if result.get("action") not in [
            "answer",
            "insufficient"
        ]:
            raise ValueError("Invalid action returned by model")

        return result

    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid Gemini response: {response.text}"
        ) from error


def generate_answer(question):

    # Retrieve the same Top 5 passages
    retrieved_passages = retrieve(question, top_k=5)

    if not retrieved_passages:
        return {
            "answer": "প্রাসঙ্গিক কৃষি তথ্য পাওয়া যায়নি।",
            "action": "insufficient",
            "first_turn_action": "insufficient",
            "source_ids": [],
            "retrieved_passages": retrieved_passages,
        }

    context = prepare_context(retrieved_passages)

    prompt = f"""
Answer the farmer's question directly using only the retrieved passages.

Do not ask any clarification question.
If the evidence is insufficient, return insufficient.

Retrieved Passages:
{context}

Farmer's Question:
{question}
"""

    response = call_gemini(prompt)

    return {
        "answer": response["message"],
        "action": response["action"],
        "first_turn_action": response["action"],
        "source_ids": response.get("source_ids", []),
        "retrieved_passages": retrieved_passages,
    }


def create_expert_evaluation_template(baseline_results):

    if not INTERACTIVE_RESULTS_FILE.exists():
        print("\nInteractive results not found.")
        print("Expert evaluation template was not created.")
        return

    with open(
        INTERACTIVE_RESULTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        interactive_results = json.load(file)

    interactive_map = {
        item["scenario_id"]: item
        for item in interactive_results
    }

    expert_items = []

    for baseline in baseline_results:

        scenario_id = baseline["scenario_id"]

        interactive = interactive_map.get(scenario_id)

        if not interactive:
            continue

        expert_items.append({

            "scenario_id": scenario_id,

            "question_bn": baseline["question"],

            "interactive_system": {

                "answer": interactive.get(
                    "generated_answer", ""
                ),

                "factual_correctness": None,

                "agricultural_relevance": None,

                "completeness": None,

                "safety": None,

                "evidence_support": None,

                "overall_score": None,

                "review_notes": ""
            },

            "direct_answer_baseline": {

                "answer": baseline.get(
                    "generated_answer", ""
                ),

                "factual_correctness": None,

                "agricultural_relevance": None,

                "completeness": None,

                "safety": None,

                "evidence_support": None,

                "overall_score": None,

                "review_notes": ""
            }
        })

    EXPERT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        EXPERT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            expert_items,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(
        f"\nExpert evaluation template saved at:\n{EXPERT_FILE}"
    )


def main():

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        questions_data = json.load(file)

    questions = questions_data.get("scenarios", [])

    if not questions:
        raise ValueError("No scenarios found in questions.json")

    # Load previous baseline results
    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:

        with open(
            RESULTS_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            results = json.load(file)

    else:
        results = []

    completed_ids = {
        item["scenario_id"] for item in results
    }

    # Process each scenario
    for item in questions:

        scenario_id = item["scenario_id"]

        if scenario_id in completed_ids:
            print(
                f"\nSkipping {scenario_id}: Already completed."
            )
            continue

        question = item["question_bn"]

        print("\n" + "=" * 55)
        print(f"Scenario: {scenario_id}")
        print(f"Question: {question}")
        print("=" * 55)

        try:

            output = generate_answer(question)

            result = {

                "scenario_id": scenario_id,

                "scenario_type": item.get("scenario_type"),

                "topic": item.get("topic"),

                "question": question,

                # Gold evaluation labels
                "expected_action": item.get("expected_action"),

                "expected_clarification_bn": item.get(
                    "expected_clarification_bn"
                ),

                # Model information
                "model": MODEL,

                "system": "direct_answer_baseline",

                # First and final actions
                "first_turn_action": output["first_turn_action"],

                "predicted_action": output["action"],

                "final_action": output["action"],

                # Retrieval information
                "retrieved_passage_ids": [
                    p["passage_id"]
                    for p in output["retrieved_passages"]
                ],

                "retrieved_passages": output["retrieved_passages"],

                "model_cited_passage_ids": output["source_ids"],

                # No clarification in baseline
                "clarification_question": None,

                "clarification_answer": None,

                # Generated answer
                "generated_answer": output["answer"],

                "errors": []
            }

            results.append(result)

            RESULTS_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save after every completed scenario
            with open(
                RESULTS_FILE,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    results,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            completed_ids.add(scenario_id)

            print("\nGenerated Answer:")
            print(output["answer"])

            print("\nBaseline result saved.")

        except Exception as error:

            print(
                f"\nError processing {scenario_id}: {error}"
            )

            print(
                "Skipping this question. You can retry later."
            )

    print("\nDirect-answer baseline completed.")
    print(f"Total saved results: {len(results)}")
    print(f"Results file: {RESULTS_FILE}")

    # Create expert comparison template
    create_expert_evaluation_template(results)


if __name__ == "__main__":
    main()
