from langchain_core.documents import Document


def reciprocal_rank_fusion(
    *ranked_lists,
    k: int = 60,
) -> list[Document]:
    """
    Reciprocal Rank Fusion over any number of ranked lists.
    """

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for results in ranked_lists:

        for rank, (doc, _) in enumerate(results):

            key = doc.page_content

            scores[key] = (
                scores.get(key, 0.0)
                + 1.0 / (rank + k)
            )

            doc_map[key] = doc

    ranked_keys = sorted(
        scores,
        key=lambda x: scores[x],
        reverse=True
    )

    return [doc_map[k] for k in ranked_keys]