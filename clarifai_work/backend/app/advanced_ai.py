"""Optional multilingual generation and semantic validation helpers."""
import math, re
from functools import lru_cache
import httpx
from .config import settings

async def llm_chat(messages, temperature=0.2, max_tokens=900):
    if not settings.llm_api_key:
        return None
    url = settings.llm_base_url.rstrip('/') + '/chat/completions'
    headers = {'Authorization': f'Bearer {settings.llm_api_key}', 'Content-Type': 'application/json'}
    payload = {'model': settings.llm_model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    return data['choices'][0]['message']['content'].strip()

async def generate_grounded_answer(question, passages, language='English'):
    if not passages:
        return {'answer': 'I could not find supporting information in the uploaded document.', 'method': 'no-evidence'}
    evidence = '\n\n'.join(f"[Page {p['page']}, chunk {p['chunk']}] {p['text']}" for p in passages)
    prompt = (
        'Answer the user question using ONLY the supplied evidence. Do not add outside facts. '
        'If evidence is insufficient, say so. Cite every factual paragraph with [Page N]. '
        'Do not invent page numbers. Give a clear, complete answer, with concise bullet points when useful.\n\n'
        f'Response language: {language}\nQuestion: {question}\nEvidence:\n{evidence}'
    )
    try:
        answer = await llm_chat([
            {'role':'system','content':'You are ClarifAI, a careful document-grounded assistant. Never fabricate evidence or citations.'},
            {'role':'user','content':prompt}
        ])
        if answer:
            return {'answer': answer, 'method': 'llm-grounded'}
    except Exception as exc:
        return {'answer': '\n\n'.join(p['text'] for p in passages), 'method':'extractive-fallback', 'warning':f'LLM unavailable ({type(exc).__name__}); showing retrieved evidence.'}
    return {'answer': '\n\n'.join(p['text'] for p in passages), 'method':'extractive-fallback', 'warning':'Configure LLM_API_KEY for generated answers; retrieved evidence is shown instead.'}

async def multilingual_response(text, target_language):
    if target_language.lower() in ('english','en',''):
        return {'text': text, 'language': target_language or 'English', 'method':'original'}
    translated = await llm_chat([
        {'role':'system','content':f'Translate the following text into {target_language}. Preserve meaning, names, numbers, negation and formatting. Return only the translation.'},
        {'role':'user','content':text}
    ], temperature=0.0, max_tokens=1200)
    if translated:
        return {'text':translated,'language':target_language,'method':'llm-translation'}
    return {'text':text,'language':'English','method':'fallback-original','warning':'Set LLM_API_KEY to enable multilingual translation.'}

NEGATIONS = {'not','never','no','cannot','cant','without','neither','nor','नहीं','नही','ಇಲ್ಲ','ಅಲ್ಲ','இல்லை','కాదు','లేదా'}
NUMBER_RE = re.compile(r'\b\d+(?:[.,]\d+)?\b')

@lru_cache(maxsize=1)
def _multilingual_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('intfloat/multilingual-e5-small')

def semantic_validation(original, candidate, language='English'):
    if not original.strip() or not candidate.strip():
        raise ValueError('original and candidate are required')
    try:
        model = _multilingual_encoder()
        vectors = model.encode([f'query: {original}', f'passage: {candidate}'], normalize_embeddings=True)
        similarity = float(vectors[0] @ vectors[1])
        model_name = 'intfloat/multilingual-e5-small'
    except ImportError:
        raise RuntimeError('Install requirements-ai.txt to enable multilingual semantic validation')
    o_words = set(re.findall(r'\w+', original.lower()))
    c_words = set(re.findall(r'\w+', candidate.lower()))
    o_neg = sorted(o_words & NEGATIONS); c_neg = sorted(c_words & NEGATIONS)
    o_nums = NUMBER_RE.findall(original); c_nums = NUMBER_RE.findall(candidate)
    flags=[]
    if bool(o_neg) != bool(c_neg): flags.append('Possible negation change')
    if o_nums != c_nums: flags.append('Numbers or dates differ')
    if similarity < 0.65: flags.append('Low cross-lingual semantic similarity')
    return {'similarity':round(similarity,4),'model':model_name,'language_hint':language,
            'negation_original':o_neg,'negation_candidate':c_neg,'numbers_original':o_nums,'numbers_candidate':c_nums,
            'warnings':flags,'likely_preserved':similarity >= 0.78 and not flags,
            'notice':'Similarity is a screening signal, not proof of equivalent meaning. Human review is required.'}

async def translate_analysis_result(result, target_language):
    if target_language.lower() in ('english','en',''):
        return result
    import json
    translated = await llm_chat([
        {'role':'system','content':f'Translate all human-readable string values in this JSON into {target_language}. Preserve JSON keys, structure, numeric offsets, booleans, and exact spans from the original text. Return valid JSON only.'},
        {'role':'user','content':json.dumps(result,ensure_ascii=False)}
    ], temperature=0.0, max_tokens=1500)
    if not translated:
        result['translation_warning']='Set LLM_API_KEY to translate structured analysis into the selected language.'
        return result
    try:
        parsed=json.loads(translated)
        parsed['language']=target_language
        return parsed
    except Exception:
        result['translation_warning']='Could not safely translate structured analysis; English result retained.'
        return result
