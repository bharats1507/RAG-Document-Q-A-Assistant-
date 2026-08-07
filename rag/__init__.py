"""
rag package
-----------
A small, dependency-light Retrieval-Augmented Generation (RAG) pipeline:

    extraction  -> pull raw text out of uploaded files (PDF / TXT / MD)
    chunking    -> split long text into overlapping, retrievable chunks
    embeddings  -> turn chunks (and queries) into vectors
    retrieval   -> similarity search over the vector store
    generation  -> turn (query + retrieved context) into a grounded answer
"""
