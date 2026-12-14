from contextiq.retrieval.retriever import load_vector_store, retrieve


def test_db_contents():
    store = load_vector_store()
    count = store._collection.count()
    print("\nChunks in DB:", count)
    assert count > 0, "DB is EMPTY -> index a document first."

    for r in retrieve("project overview", k=3):
        print(f"\n[{r['source']} p{r['page']} score={r['score']:.3f}]")
        print(r["content"][:200])