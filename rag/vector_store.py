
import os
import pickle

import faiss
import numpy as np


class FAISSVectorStore:

    def __init__(self, embedding_dimension=384):

        self.embedding_dimension = embedding_dimension

        # Create an exact inner-product index
        self.index = faiss.IndexFlatIP(
            self.embedding_dimension
        )

        # Store metadata corresponding to each vector
        self.metadata = []


    def add_embeddings(self, embeddings, metadata):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension mismatch."
            )

        if len(embeddings) != len(metadata):
            raise ValueError(
                "Number of embeddings and metadata must match."
            )

        if len(embeddings) == 0:
            raise ValueError(
                "Cannot add an empty embedding collection."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        if np.any(np.linalg.norm(embeddings, axis=1) == 0):
            raise ValueError(
                "Embedding vectors cannot have zero magnitude."
            )

        # Add vectors to FAISS
        self.index.add(embeddings)

        # Keep metadata in the same order
        self.metadata.extend(metadata)


    def search(self, query_embedding, top_k=3):

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim != 1:
            raise ValueError(
                "Query embedding must be a 1D vector."
            )

        if query_embedding.shape[0] != self.embedding_dimension:
            raise ValueError(
                "Query embedding dimension mismatch."
            )

        if not np.isfinite(query_embedding).all():
            raise ValueError(
                "Query embedding contains invalid values."
            )

        if np.linalg.norm(query_embedding) == 0:
            raise ValueError(
                "Query embedding cannot have zero magnitude."
            )

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError(
                "top_k must be a positive integer."
            )

        if self.index.ntotal == 0:
            return []

        # FAISS expects a 2D query array
        query_embedding = np.expand_dims(
            query_embedding,
            axis=0
        )

        # Search the index
        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            results.append({
                "score": float(score),
                "metadata": self.metadata[index]
            })

        return results


    def save(self, directory):

        """
        Save FAISS index and metadata to disk.
        """

        os.makedirs(
            directory,
            exist_ok=True
        )

        index_path = os.path.join(
            directory,
            "faiss_index.bin"
        )

        metadata_path = os.path.join(
            directory,
            "metadata.pkl"
        )

        # Save FAISS index
        faiss.write_index(
            self.index,
            index_path
        )

        # Save metadata
        with open(metadata_path, "wb") as file:

            pickle.dump(
                self.metadata,
                file
            )


    @classmethod
    def load(cls, directory):

        """
        Load FAISS index and metadata from disk.
        """

        index_path = os.path.join(
            directory,
            "faiss_index.bin"
        )

        metadata_path = os.path.join(
            directory,
            "metadata.pkl"
        )

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                "FAISS index file not found."
            )

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                "Metadata file not found."
            )

        # Load FAISS index
        index = faiss.read_index(
            index_path
        )

        # Load metadata
        with open(metadata_path, "rb") as file:

            metadata = pickle.load(file)

        # Verify consistency
        if index.ntotal != len(metadata):
            raise ValueError(
                "FAISS index and metadata are inconsistent."
            )

        # Reconstruct vector store
        vector_store = cls(
            embedding_dimension=index.d
        )

        vector_store.index = index
        vector_store.metadata = metadata

        return vector_store
