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
RESULTS_FILE = BASE_DIR / "results" / "experiment_results_interactive.json"


# Load environment variables
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env file")


# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


# System prompt
SYSTEM_PROMPT = """
You are an agricultural advisory assistant specializing in rice cultivation
in Bangladesh.

Your task is to provide evidence-based agricultural advice and identify
when clarification is necessary.

Instructions:

1. Use only the retrieved passages as agricultural evidence.
2. Never use external knowledge or unsupported assumptions.
3. Always write the farmer-facing response in Bangla.
4. Cite the passage IDs supporting your response.
5. Check whether essential information is missing before giving advice.
6. If essential information is missing, ask exactly ONE short and specific
   clarification question.
7. Do not provide a final recommendation in a clarification response.
8. Do not ask unnecessary questions when sufficient information is available.
9. Do not invent symptoms, dates, measurements, quantities, or conditions.
10. If the retrieved passages do not contain sufficient evidence,
    return insufficient instead of guessing.

When the farmer has already answered a clarification question:
- Consider both the original question and the clarification answer.
- Use the retrieved passages to prepare the final recommendation.
- If the information is still insufficient, do not guess.
- Do not repeatedly ask the same clarification question.

Return ONLY valid JSON in this format:

For clarification:
{
    "action": "clarify",
    "message": "একটি সংক্ষিপ্ত clarification question",
    "source_ids": ["P001"]
}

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
clarify, answer, insufficient.

The message must always be in Bangla.
The source_ids must contain only IDs of supplied retrieved passages.
"""


def prepare_context(retrieved_passages):

    # Prepare retrieved passage context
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

    # Generate a structured JSON response
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    # Parse model response
    try:
        result = json.loads(response.text)

        if result.get("action") not in [
            "clarify",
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

    # Retrieve relevant passages using BM25
    retrieved_passages = retrieve(question, top_k=5)

    if not retrieved_passages:
        return {
            "answer": "প্রাসঙ্গিক কৃষি তথ্য পাওয়া যায়নি।",
            "action": "insufficient",
            "first_turn_action": "insufficient",
            "source_ids": [],
            "retrieved_passages": retrieved_passages,
            "clarification_question": None,
            "clarification_answer": None,
        }

    # Prepare retrieved context
    context = prepare_context(retrieved_passages)

    # First model call
    first_prompt = f"""
Analyze the farmer's original question.

Determine whether essential information is missing.
If clarification is needed, ask exactly one question.
Otherwise, provide a direct evidence-based answer.

Retrieved Passages:
{context}

Farmer's Original Question:
{question}
"""

    first_response = call_gemini(first_prompt)

    # Save the model's first decision before any clarification
    first_turn_action = first_response["action"]

    clarification_question = None
    clarification_answer = None

    # Handle clarification
    if first_response["action"] == "clarify":

        clarification_question = first_response["message"]

        print("\nGemini needs clarification:")
        print(clarification_question)

        # Get the farmer's clarification answer
        clarification_answer = input(
            "\nFarmer's clarification answer: "
        ).strip()

        if not clarification_answer:
            return {
                "answer": "কোনো অতিরিক্ত তথ্য পাওয়া যায়নি। তাই নির্ভরযোগ্য পরামর্শ দেওয়া সম্ভব নয়।",
                "action": "insufficient",
                "first_turn_action": first_turn_action,
                "source_ids": [],
                "retrieved_passages": retrieved_passages,
                "clarification_question": clarification_question,
                "clarification_answer": None,
            }

        # Second model call with the farmer's clarification
        second_prompt = f"""
The farmer originally asked:

{question}

You asked the following clarification question:

{clarification_question}

The farmer's clarification answer is:

{clarification_answer}

Now consider the original question and the clarification answer together.

Use ONLY the retrieved passages below.
If sufficient information is available, provide the final recommendation.
If the information is still insufficient, do not guess or invent advice.
Do not ask another clarification question.

Retrieved Passages:
{context}
"""

        second_response = call_gemini(second_prompt)

        # Do not allow repeated clarification in this experiment
        if second_response["action"] == "clarify":
            second_response = {
                "action": "insufficient",
                "message": "অতিরিক্ত তথ্য পাওয়ার পরও প্রদত্ত নথির ভিত্তিতে নির্ভরযোগ্য পরামর্শ দেওয়া সম্ভব নয়।",
                "source_ids": second_response.get("source_ids", [])
            }

        final_response = second_response

    else:
        final_response = first_response

    return {
        "answer": final_response["message"],
        "action": final_response["action"],
        "first_turn_action": first_turn_action,
        "source_ids": final_response.get("source_ids", []),
        "retrieved_passages": retrieved_passages,
        "clarification_question": clarification_question,
        "clarification_answer": clarification_answer,
    }


def main():

    # Check whether the questions file exists
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    # Load questions from JSON
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions_data = json.load(file)

    questions = questions_data.get("scenarios", [])

    if not questions:
        raise ValueError("No scenarios found in questions.json")

    # Load previous interactive results
    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)
    else:
        results = []

    # Identify completed scenarios
    completed_ids = {
        item["scenario_id"] for item in results
    }

    # Process each scenario
    for item in questions:

        scenario_id = item["scenario_id"]

        # Skip completed scenarios
        if scenario_id in completed_ids:
            print(f"\nSkipping {scenario_id}: Already completed.")
            continue

        question = item["question_bn"]

        print("\n" + "=" * 55)
        print(f"Scenario: {scenario_id}")
        print(f"Question: {question}")
        print("=" * 55)

        try:

            # Generate answer and handle clarification
            output = generate_answer(question)

            # Prepare experiment result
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
                "missing_information": item.get(
                    "missing_information"
                ),

                # Model output
                "model": MODEL,

                # First decision and final decision
                "first_turn_action": output["first_turn_action"],
                "predicted_action": output["action"],
                "final_action": output["action"],

                # Retrieval information
                "retrieved_passage_ids": [
                    p["passage_id"]
                    for p in output["retrieved_passages"]
                ],

                "model_cited_passage_ids": output.get(
                    "source_ids", []
                ),

                "retrieved_passages": output["retrieved_passages"],

                # Conversation history
                "clarification_question": output[
                    "clarification_question"
                ],

                "clarification_answer": output[
                    "clarification_answer"
                ],

                # Final response
                "generated_answer": output["answer"],

                "errors": []
            }

            # Add result to the list
            results.append(result)

            # Create results directory
            RESULTS_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save after every completed scenario
            with open(RESULTS_FILE, "w", encoding="utf-8") as file:
                json.dump(
                    results,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            completed_ids.add(scenario_id)

            print("\nFinal Generated Answer:")
            print(output["answer"])

            print("\nResult saved successfully.")

        except Exception as error:

            print(f"\nError processing {scenario_id}: {error}")
            print("Skipping this question. You can retry later.")

    # Final summary
    print("\nGeneration process completed.")
    print(f"Total saved results: {len(results)}")
    print(f"Results file: {RESULTS_FILE}")


if __name__ == "__main__":
    main()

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
RESULTS_FILE = BASE_DIR / "results" / "experiment_results_interactive.json"


# Load environment variables
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env file")


# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


# System prompt
SYSTEM_PROMPT = """
You are an agricultural advisory assistant specializing in rice cultivation
in Bangladesh.

Your task is to provide evidence-based agricultural advice and identify
when clarification is necessary.

Instructions:

1. Use only the retrieved passages as agricultural evidence.
2. Never use external knowledge or unsupported assumptions.
3. Always write the farmer-facing response in Bangla.
4. Cite the passage IDs supporting your response.
5. Check whether essential information is missing before giving advice.
6. If essential information is missing, ask exactly ONE short and specific
   clarification question.
7. Do not provide a final recommendation in a clarification response.
8. Do not ask unnecessary questions when sufficient information is available.
9. Do not invent symptoms, dates, measurements, quantities, or conditions.
10. If the retrieved passages do not contain sufficient evidence,
    return insufficient instead of guessing.

When the farmer has already answered a clarification question:
- Consider both the original question and the clarification answer.
- Use the retrieved passages to prepare the final recommendation.
- If the information is still insufficient, do not guess.
- Do not repeatedly ask the same clarification question.

Return ONLY valid JSON in this format:

For clarification:
{
    "action": "clarify",
    "message": "একটি সংক্ষিপ্ত clarification question",
    "source_ids": ["P001"]
}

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
clarify, answer, insufficient.

The message must always be in Bangla.
The source_ids must contain only IDs of supplied retrieved passages.
"""


def prepare_context(retrieved_passages):

    # Prepare retrieved passage context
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

    # Generate a structured JSON response
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    # Parse model response
    try:
        result = json.loads(response.text)

        if result.get("action") not in [
            "clarify",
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

    # Retrieve relevant passages using BM25
    retrieved_passages = retrieve(question, top_k=5)

    if not retrieved_passages:
        return {
            "answer": "প্রাসঙ্গিক কৃষি তথ্য পাওয়া যায়নি।",
            "action": "insufficient",
            "first_turn_action": "insufficient",
            "source_ids": [],
            "retrieved_passages": retrieved_passages,
            "clarification_question": None,
            "clarification_answer": None,
        }

    # Prepare retrieved context
    context = prepare_context(retrieved_passages)

    # First model call
    first_prompt = f"""
Analyze the farmer's original question.

Determine whether essential information is missing.
If clarification is needed, ask exactly one question.
Otherwise, provide a direct evidence-based answer.

Retrieved Passages:
{context}

Farmer's Original Question:
{question}
"""

    first_response = call_gemini(first_prompt)

    # Save the model's first decision before any clarification
    first_turn_action = first_response["action"]

    clarification_question = None
    clarification_answer = None

    # Handle clarification
    if first_response["action"] == "clarify":

        clarification_question = first_response["message"]

        print("\nGemini needs clarification:")
        print(clarification_question)

        # Get the farmer's clarification answer
        clarification_answer = input(
            "\nFarmer's clarification answer: "
        ).strip()

        if not clarification_answer:
            return {
                "answer": "কোনো অতিরিক্ত তথ্য পাওয়া যায়নি। তাই নির্ভরযোগ্য পরামর্শ দেওয়া সম্ভব নয়।",
                "action": "insufficient",
                "first_turn_action": first_turn_action,
                "source_ids": [],
                "retrieved_passages": retrieved_passages,
                "clarification_question": clarification_question,
                "clarification_answer": None,
            }

        # Second model call with the farmer's clarification
        second_prompt = f"""
The farmer originally asked:

{question}

You asked the following clarification question:

{clarification_question}

The farmer's clarification answer is:

{clarification_answer}

Now consider the original question and the clarification answer together.

Use ONLY the retrieved passages below.
If sufficient information is available, provide the final recommendation.
If the information is still insufficient, do not guess or invent advice.
Do not ask another clarification question.

Retrieved Passages:
{context}
"""

        second_response = call_gemini(second_prompt)

        # Do not allow repeated clarification in this experiment
        if second_response["action"] == "clarify":
            second_response = {
                "action": "insufficient",
                "message": "অতিরিক্ত তথ্য পাওয়ার পরও প্রদত্ত নথির ভিত্তিতে নির্ভরযোগ্য পরামর্শ দেওয়া সম্ভব নয়।",
                "source_ids": second_response.get("source_ids", [])
            }

        final_response = second_response

    else:
        final_response = first_response

    return {
        "answer": final_response["message"],
        "action": final_response["action"],
        "first_turn_action": first_turn_action,
        "source_ids": final_response.get("source_ids", []),
        "retrieved_passages": retrieved_passages,
        "clarification_question": clarification_question,
        "clarification_answer": clarification_answer,
    }


def main():

    # Check whether the questions file exists
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    # Load questions from JSON
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions_data = json.load(file)

    questions = questions_data.get("scenarios", [])

    if not questions:
        raise ValueError("No scenarios found in questions.json")

    # Load previous interactive results
    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)
    else:
        results = []

    # Identify completed scenarios
    completed_ids = {
        item["scenario_id"] for item in results
    }

    # Process each scenario
    for item in questions:

        scenario_id = item["scenario_id"]

        # Skip completed scenarios
        if scenario_id in completed_ids:
            print(f"\nSkipping {scenario_id}: Already completed.")
            continue

        question = item["question_bn"]

        print("\n" + "=" * 55)
        print(f"Scenario: {scenario_id}")
        print(f"Question: {question}")
        print("=" * 55)

        try:

            # Generate answer and handle clarification
            output = generate_answer(question)

            # Prepare experiment result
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
                "missing_information": item.get(
                    "missing_information"
                ),

                # Model output
                "model": MODEL,

                # First decision and final decision
                "first_turn_action": output["first_turn_action"],
                "predicted_action": output["action"],
                "final_action": output["action"],

                # Retrieval information
                "retrieved_passage_ids": [
                    p["passage_id"]
                    for p in output["retrieved_passages"]
                ],

                "model_cited_passage_ids": output.get(
                    "source_ids", []
                ),

                "retrieved_passages": output["retrieved_passages"],

                # Conversation history
                "clarification_question": output[
                    "clarification_question"
                ],

                "clarification_answer": output[
                    "clarification_answer"
                ],

                # Final response
                "generated_answer": output["answer"],

                "errors": []
            }

            # Add result to the list
            results.append(result)

            # Create results directory
            RESULTS_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save after every completed scenario
            with open(RESULTS_FILE, "w", encoding="utf-8") as file:
                json.dump(
                    results,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            completed_ids.add(scenario_id)

            print("\nFinal Generated Answer:")
            print(output["answer"])

            print("\nResult saved successfully.")

        except Exception as error:

            print(f"\nError processing {scenario_id}: {error}")
            print("Skipping this question. You can retry later.")

    # Final summary
    print("\nGeneration process completed.")
    print(f"Total saved results: {len(results)}")
    print(f"Results file: {RESULTS_FILE}")


if __name__ == "__main__":
    main()