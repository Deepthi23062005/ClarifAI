import math
_model = None

def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return _model

def embed_texts(texts):
    vectors = _get_model().encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]

def cosine(a,b):
    if not a or not b or len(a)!=len(b): return 0.0
    dot=sum(x*y for x,y in zip(a,b))
    na=math.sqrt(sum(x*x for x in a)); nb=math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0.0

def steer_embedding(original,target,alpha):
    if not 0 <= alpha <= 1: raise ValueError("alpha must be between 0 and 1")
    a,b=embed_texts([original,target])
    mixed=[x+alpha*(y-x) for x,y in zip(a,b)]
    return {"original_embedding":a,"target_embedding":b,"steered_embedding":mixed,
            "alpha":alpha,"similarity_to_original":cosine(a,mixed),
            "similarity_to_target":cosine(b,mixed),
            "warning":"Embedding interpolation changes a vector, not readable text."}
