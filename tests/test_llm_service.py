
from services.llm_service import generate_answer


def test_generate_answer():

    context = """
    DocuMind is an AI-powered document intelligence assistant.
    It supports PDF, DOCX, XLSX, CSV and TXT files.
    It uses FAISS for vector similarity search.
    Gemini generates answers using retrieved document context.
    """

    question = "Which vector database technology does DocuMind use?"

    print("\nTesting Gemini LLM service...\n")

    answer = generate_answer(
        question=question,
        context=context
    )

    print("=" * 60)
    print("QUESTION")
    print("=" * 60)
    print(question)

    print("\n" + "=" * 60)
    print("GEMINI ANSWER")
    print("=" * 60)
    print(answer)

    assert isinstance(answer, str)
    assert len(answer) > 0

    print("\nLLM SERVICE TEST PASSED!")


if __name__ == "__main__":
    test_generate_answer()
