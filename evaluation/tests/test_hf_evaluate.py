from evaluation.hf_evaluate import _problem_and_answer, _score_prediction


def test_gsm8k_record_adapter_extracts_final_answer():
    problem, answer = _problem_and_answer(
        "gsm8k",
        {"question": "What is 20 + 22?", "answer": "Reasoning. #### 42"},
    )
    assert problem == "What is 20 + 22?"
    assert answer == "42"


def test_math500_record_adapter_prefers_short_reference_answer():
    problem, answer = _problem_and_answer(
        "math500",
        {
            "problem": "What is 6 times 7?",
            "solution": "A long derivation ending in \\boxed{42}.",
            "answer": "42",
        },
    )
    assert problem == "What is 6 times 7?"
    assert answer == "42"


def test_boxed_integer_is_scored_correctly():
    correct, _, _ = _score_prediction("The answer is \\boxed{42}.", "42")
    assert correct


def test_wrong_boxed_integer_is_rejected():
    correct, _, _ = _score_prediction("The answer is \\boxed{41}.", "42")
    assert not correct


def test_math500_incomplete_box_does_not_fall_back_to_reasoning_number():
    # Historical example 12: the old MATH verifier marked this incomplete
    # generation wrong.  Accepting the earlier 284 changes 322/500 to 323/500.
    prediction = "The reasoning mentions 284, but generation ends at \\boxed{28"
    correct, _, _ = _score_prediction(prediction, "284", "math500")
    assert not correct
