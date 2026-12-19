
from pathlib import Path
from rag.vector_store import FAISSVectorStore
from rag.retrieval import retrieve_documents

SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

STORAGE_DIRECTORY = Path("data/sessions") / SESSION_ID


def diagnose():

    print("\nTEST 1: Load current Streamlit session")

    # IMPORTANT: load() returns a NEW vector store.
    store = FAISSVectorStore.load(str(STORAGE_DIRECTORY))

    print("Total vectors:", store.index.ntotal)
    print("Metadata records:", len(store.metadata))

    print("\nTEST 2: Inspect stored document text")

    for item in store.metadata:

        print("\nFilename:", item.get("filename"))
        print("Document ID:", item.get("document_id"))

        text = item.get("text", "")

        print("Text preview:", text[:500])

        if "@" in text:
            print("EMAIL-LIKE TEXT FOUND!")

    print("\nTEST 3: Test email retrieval")

    results = retrieve_documents(
        query="What is the email address of Arpan Goswami?",
        vector_store=store,
        top_k=5,
        score_threshold=0.0
    )

    print("\nRetrieved chunks:", len(results))

    for result in results:

        print("\nFilename:", result["filename"])
        print("Score:", result["score"])
        print("Retrieved text:")
        print(result["text"])


if __name__ == "__main__":
    diagnose()
