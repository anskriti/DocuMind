
from pathlib import Path
from rag.vector_store import FAISSVectorStore

SESSIONS_DIRECTORY = Path("data/sessions")


def inspect_all_sessions():

    print("\nSCANNING ALL DOCUMENT SESSIONS")
    print("=" * 60)

    for session_directory in SESSIONS_DIRECTORY.iterdir():

        if not session_directory.is_dir():
            continue

        index_file = session_directory / "faiss_index.bin"
        metadata_file = session_directory / "metadata.pkl"

        if not index_file.exists() or not metadata_file.exists():
            continue

        print("\nSESSION ID:", session_directory.name)

        try:
            vector_store = FAISSVectorStore()
            vector_store.load(str(session_directory))

            print("Total stored records:", len(vector_store.metadata))

            for metadata in vector_store.metadata:
                print("Filename:", metadata.get("filename"))
                print("Document ID:", metadata.get("document_id"))
                print("-" * 40)

        except Exception as error:
            print("Could not load session:", error)


if __name__ == "__main__":
    inspect_all_sessions()
