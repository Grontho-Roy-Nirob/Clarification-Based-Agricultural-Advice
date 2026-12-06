import json
import re
import unicodedata
from pathlib import Path
from collections import Counter



# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "processed" / "questions.json"
REFERENCE_FILE = BASE_DIR / "data" / "processed" / "reference_answers.json"
PASSAGES_FILE = BASE_DIR / "data" / "processed" / "passages.json"

RESULTS_FILE = BASE_DIR / "results" / "experiment_results_interactive.json"
OUTPUT_FILE = BASE_DIR / "results" / "evaluation_summary.json"


# 2. JSON loading
def load_json(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_list(data, possible_keys):
    """
    Supports JSON stored as a list
    or inside a dictionary.
    """

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in possible_keys:

            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(
        f"Could not find a list using keys: {possible_keys}"
    )


def get_scenario_id(item):

    return str(
        item.get("scenario_id", "")
    ).strip()


# 3. Text normalization and similarity
def normalize_text(text):

    if not text:
        return []

    text = unicodedata.normalize(
        "NFKC", str(text)
    )

    text = text.lower()

    # Keep Bengali, English and numeric tokens
    tokens = re.findall(
        r"[\u0980-\u09FF]+|[a-z]+|\d+(?:\.\d+)?",
        text
    )

    return tokens


def calculate_similarity(reference, generated):
    """
    Token-level F1 similarity.

    This is lexical similarity,
    not a factual correctness score.
    """

    reference_tokens = normalize_text(reference)
    generated_tokens = normalize_text(generated)

    if not reference_tokens or not generated_tokens:
        return 0.0

    reference_count = Counter(reference_tokens)
    generated_count = Counter(generated_tokens)

    common = sum(
        (reference_count & generated_count).values()
    )

    precision = common / len(generated_tokens)
    recall = common / len(reference_tokens)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
    ) / (
        precision + recall
    )



# 4. Action normalization
def normalize_action(action):

    if not action:
        return ""

    action = str(action).strip().lower()

    if action in ["clarify", "clarify_then_answer"]:
        return "clarify"

    if action in ["answer", "insufficient"]:
        return action

    return action



# 5. Source ID normalization
def normalize_source_id(source_id):
    """
    Converts:
    S01_seed_aged -> S01
    S02_seedling_distance -> S02
    """

    source_id = str(source_id).strip().upper()

    match = re.match(
        r"^(S\d+)",
        source_id
    )

    if match:
        return match.group(1)

    return source_id


# 6. Prepare passage source mapping
def create_passage_mapping(passages):

    mapping = {}

    for passage in passages:

        passage_id = str(
            passage.get("passage_id", "")
        ).strip()

        if passage_id:

            mapping[passage_id] = str(
                passage.get("document_id", "")
            ).strip()

    return mapping


def get_retrieved_ids(result):
    """
    Reads retrieved passage IDs
    from experiment results.
    """

    ids = result.get(
        "retrieved_passage_ids", []
    )

    if ids:

        return [
            str(item)
            for item in ids
        ]

    # Fallback: extract IDs from retrieved_passages
    retrieved_passages = result.get(
        "retrieved_passages", []
    )

    return [
        str(item.get("passage_id"))
        for item in retrieved_passages
        if isinstance(item, dict)
        and item.get("passage_id")
    ]


def get_expected_sources(question, reference):

    sources = set()

    for source in question.get("source_ids", []):

        sources.add(
            normalize_source_id(source)
        )

    for source in reference.get(
        "supporting_source_ids", []
    ):

        sources.add(
            normalize_source_id(source)
        )

    return sources


def get_retrieved_sources(retrieved_ids, passage_mapping):

    sources = set()

    for passage_id in retrieved_ids:

        source_id = passage_mapping.get(
            passage_id
        )

        if source_id:

            sources.add(
                normalize_source_id(source_id)
            )

    return sources



# 7. Main evaluation
def evaluate():

    print("\nLoading project files...")

    questions_data = load_json(QUESTIONS_FILE)
    reference_data = load_json(REFERENCE_FILE)
    passages_data = load_json(PASSAGES_FILE)
    results_data = load_json(RESULTS_FILE)

    questions = get_list(
        questions_data,
        ["scenarios"]
    )

    references = get_list(
        reference_data,
        ["answers"]
    )

    passages = get_list(
        passages_data,
        ["passages"]
    )

    experiment_results = get_list(
        results_data,
        ["results", "scenarios"]
    )

    # Create lookup dictionaries
    question_map = {
        get_scenario_id(item): item
        for item in questions
    }

    reference_map = {
        get_scenario_id(item): item
        for item in references
    }

    result_map = {
        get_scenario_id(item): item
        for item in experiment_results
    }

    passage_mapping = create_passage_mapping(
        passages
    )

    print(f"Questions: {len(questions)}")
    print(f"Reference answers: {len(references)}")
    print(f"Experiment results: {len(experiment_results)}")

    
    # Metric counters
    action_correct = 0
    action_evaluated = 0

    clarification_scores = []
    answer_scores = []

    retrieval_hits = 0
    retrieval_scores = []

    citation_valid = 0
    citation_total = 0

    scenario_reports = []

    
    # 8. Evaluate each scenario
    for scenario_id, question in question_map.items():

        reference = reference_map.get(
            scenario_id, {}
        )

        result = result_map.get(
            scenario_id, {}
        )

        
        # Expected and predicted action
        expected_action = normalize_action(
            question.get(
                "expected_action",
                reference.get("expected_action", "")
            )
        )

        # Evaluate the FIRST model decision
        first_turn_action = normalize_action(
            result.get("first_turn_action", "")
        )

        # Keep the final action separately
        final_action = normalize_action(
            result.get(
                "final_action",
                result.get("predicted_action", "")
            )
        )

        
        # First-turn action accuracy
        action_correct_value = None

        if expected_action and first_turn_action:

            action_evaluated += 1

            action_correct_value = (
                expected_action == first_turn_action
            )

            if action_correct_value:
                action_correct += 1

        
        # Clarification similarity
        expected_clarification = (
            reference.get("clarification_bn")
            or question.get(
                "expected_clarification_bn", ""
            )
        )

        generated_clarification = result.get(
            "clarification_question", ""
        )

        clarification_similarity = None

        if (
            expected_clarification
            and generated_clarification
        ):

            clarification_similarity = calculate_similarity(
                expected_clarification,
                generated_clarification
            )

            clarification_scores.append(
                clarification_similarity
            )

        
        # Final answer similarity
        reference_answer = reference.get(
            "reference_answer_bn", ""
        )

        generated_answer = result.get(
            "generated_answer", ""
        )

        answer_similarity = None

        if reference_answer and generated_answer:

            answer_similarity = calculate_similarity(
                reference_answer,
                generated_answer
            )

            answer_scores.append(
                answer_similarity
            )

        
        # Retrieval Recall@5
        retrieved_ids = get_retrieved_ids(result)

        expected_sources = get_expected_sources(
            question,
            reference
        )

        # Only Top 5 passages are considered
        top_5_ids = retrieved_ids[:5]

        retrieved_sources = get_retrieved_sources(
            top_5_ids,
            passage_mapping
        )

        retrieval_recall = None

        if expected_sources:

            matched_sources = (
                expected_sources & retrieved_sources
            )

            retrieval_recall = (
                len(matched_sources)
                / len(expected_sources)
            )

            retrieval_scores.append(
                retrieval_recall
            )

            if matched_sources:
                retrieval_hits += 1

       
        # Citation precision
        cited_ids = [
            str(item)
            for item in result.get(
                "model_cited_passage_ids", []
            )
        ]

        citation_precision = None

        if cited_ids:

            valid_citations = (
                set(cited_ids) & set(retrieved_ids)
            )

            citation_total += len(cited_ids)

            citation_valid += len(valid_citations)

            citation_precision = (
                len(valid_citations)
                / len(cited_ids)
            )

        # Manual review fields
        scenario_report = {

            "scenario_id": scenario_id,

            "question_bn": question.get(
                "question_bn", ""
            ),

            "expected_action": expected_action,

            "first_turn_action": first_turn_action,

            "final_action": final_action,

            "action_correct": action_correct_value,

            "expected_clarification_bn": (
                expected_clarification
            ),

            "generated_clarification_bn": (
                generated_clarification
            ),

            "clarification_similarity": (
                clarification_similarity
            ),

            "reference_answer_bn": reference_answer,

            "generated_answer_bn": generated_answer,

            "answer_similarity": answer_similarity,

            "expected_source_ids": sorted(
                expected_sources
            ),

            "retrieved_passage_ids": retrieved_ids,

            "retrieved_source_ids": sorted(
                retrieved_sources
            ),

            "retrieval_recall_at_5": retrieval_recall,

            "model_cited_passage_ids": cited_ids,

            "citation_precision": citation_precision,

            "manual_review": {

                "factual_correctness": None,

                "agricultural_expert_verified": None,

                "review_notes": ""

            }
        }

        scenario_reports.append(
            scenario_report
        )

   
    # 9. Calculate overall metrics
    action_accuracy = (
        action_correct / action_evaluated
        if action_evaluated else 0
    )

    average_clarification_similarity = (
        sum(clarification_scores)
        / len(clarification_scores)
        if clarification_scores else 0
    )

    average_answer_similarity = (
        sum(answer_scores)
        / len(answer_scores)
        if answer_scores else 0
    )

    # Average of per-scenario source recall
    retrieval_recall_at_5 = (
        sum(retrieval_scores)
        / len(retrieval_scores)
        if retrieval_scores else 0
    )

    citation_precision_overall = (
        citation_valid / citation_total
        if citation_total else 0
    )

    # 10. Create final report
    summary = {

        "project": "Clarification-Based Agricultural Advice",

        "total_scenarios": len(questions),

        "metrics": {

            "first_turn_action_accuracy": {

                "score": round(
                    action_accuracy * 100, 2
                ),

                "correct": action_correct,

                "evaluated": action_evaluated
            },

            "average_clarification_similarity": {

                "score": round(
                    average_clarification_similarity * 100, 2
                ),

                "evaluated": len(clarification_scores),

                "method": "Token-level F1"
            },

            "average_answer_similarity": {

                "score": round(
                    average_answer_similarity * 100, 2
                ),

                "evaluated": len(answer_scores),

                "method": "Token-level F1"
            },

            "retrieval_recall_at_5": {

                "score": round(
                    retrieval_recall_at_5 * 100, 2
                ),

                "matched_scenarios": retrieval_hits,

                "evaluated": len(retrieval_scores),

                "method": "Average source-level Recall@5"
            },

            "citation_precision": {

                "score": round(
                    citation_precision_overall * 100, 2
                ),

                "valid_citations": citation_valid,

                "total_citations": citation_total
            }
        },

        "important_note": (

            "Text similarity does not prove factual correctness. "

            "Agricultural recommendations require manual and "

            "expert verification."

        ),

        "scenario_results": scenario_reports
    }

    
    # 11. Save report
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 12. Print summary
    print("\n========== EVALUATION SUMMARY ==========")

    print(
        f"Total scenarios: {len(questions)}"
    )

    print(
        f"First-turn Action Accuracy: "
        f"{action_accuracy * 100:.2f}% "
        f"({action_correct}/{action_evaluated})"
    )

    print(
        f"Clarification Similarity: "
        f"{average_clarification_similarity * 100:.2f}%"
    )

    print(
        f"Answer Similarity: "
        f"{average_answer_similarity * 100:.2f}%"
    )

    print(
        f"Retrieval Recall@5: "
        f"{retrieval_recall_at_5 * 100:.2f}%"
    )

    print(
        f"Citation Precision: "
        f"{citation_precision_overall * 100:.2f}%"
    )

    print(
        "\nEvaluation completed successfully!"
    )

    print(
        f"Report saved at:\n{OUTPUT_FILE}"
    )


# Run evaluation
if __name__ == "__main__":
    evaluate()
