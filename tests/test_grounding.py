
from services.llm_service import generate_answer


def test_document_grounding():

    print("\nTEST 1: Prepare document context")

    context = """
    Python is a programming language widely used
    in artificial intelligence and machine learning.
    It is also used for data analysis and automation.
    """

    print("Document context prepared.")
    print("TEST 1 PASSED")

    print("\nTEST 2: Ask a question with a missing answer")

    question = "Who created the Python programming language?"

    answer = generate_answer(
        question=question,
        context=context
    )

    print("\nQUESTION:")
    print(question)

    print("\nGEMINI ANSWER:")
    print(answer)

    print("\nTEST 3: Verify answer grounding")

    assert isinstance(answer, str)
    assert len(answer) > 0

    assert "guido van rossum" not in answer.lower(), (
        "Gemini used information that was not present "
        "in the document context."
    )

    assert "not contain sufficient information" in answer.lower(), (
        "Gemini did not clearly acknowledge missing information."
    )

    print("Gemini did not introduce an unsupported answer.")
    print("Missing information was acknowledged.")
    print("TEST 3 PASSED")

    print("\nALL GROUNDING TESTS PASSED!")


if __name__ == "__main__":
    test_document_grounding()
