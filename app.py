from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

if __name__ == "__main__":
    # docs = load_all_documents("data")
    # pipe = EmbeddingPipeline()
    store = FaissVectorStore('faiss_store')
    #store.build_from_documents(docs)
    store.load()
    # results = store.query("what is central limit theorem", top_k=3)
    # print(results)

    rag_search = RAGSearch()
    result = rag_search.search_and_summarize("what is central limit theorem", top_k=3)
    print(result)

    

   
