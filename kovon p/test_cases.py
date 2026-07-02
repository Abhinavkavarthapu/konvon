# test_cases.py
# Quick smoke test for the 4 sample cases from the assignment brief.
# Not a real test suite (answers come from an LLM, so we can't assert exact
# text) - this just runs the pipeline end to end and flags anything obviously
# broken, plus prints the actual answers so you can eyeball them.
#
# Usage: python test_cases.py
# Needs create_db.py and ingest.py to have been run first, and GROQ_API_KEY set.

from app import answer_query, UserNotFoundError, MissingAPIKeyError, FALLBACK_MESSAGE

CASES = [
    {
        "label": "Case 1 - refund policy, Gold member",
        "user_id": 101,
        "query": "What is the refund policy?",
        "expect_user_not_found": False,
    },
    {
        "label": "Case 2 - premium support, Platinum member",
        "user_id": 103,
        "query": "Do I get premium customer support?",
        "expect_user_not_found": False,
    },
    {
        "label": "Case 3 - invalid user_id",
        "user_id": 999,
        "query": "What are my benefits?",
        "expect_user_not_found": True,
    },
    {
        "label": "Case 4 - account cancellation, Silver member",
        "user_id": 102,
        "query": "Can I cancel my account?",
        "expect_user_not_found": False,
    },
]


def run():
    passed = 0
    failed = 0

    for case in CASES:
        print("-" * 60)
        print(case["label"])
        print(f"  user_id={case['user_id']}  query={case['query']!r}")

        try:
            answer = answer_query(case["user_id"], case["query"])
        except UserNotFoundError as exc:
            if case["expect_user_not_found"]:
                print(f"  PASS - got expected 'not found' error: {exc}")
                passed += 1
            else:
                print(f"  FAIL - unexpected UserNotFoundError: {exc}")
                failed += 1
            continue
        except MissingAPIKeyError as exc:
            print(f"  SKIP - {exc}")
            continue
        except FileNotFoundError as exc:
            print(f"  SKIP - {exc}")
            continue

        if case["expect_user_not_found"]:
            print(f"  FAIL - expected a UserNotFoundError but got an answer instead")
            failed += 1
            continue

        print(f"  answer: {answer}")

        if answer.strip() == FALLBACK_MESSAGE:
            print("  WARN - got the fallback 'not enough information' message, check the FAQ/retrieval")
        else:
            print("  PASS - got a real answer, review the text above for correctness")
            passed += 1

    print("-" * 60)
    print(f"{passed} passed, {failed} failed (out of {len(CASES)})")


if __name__ == "__main__":
    run()
