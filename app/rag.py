"""Hybrid retrieval: BM25 + TF-IDF cosine, merged with Reciprocal Rank Fusion."""
import re, math, pathlib
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

STOP = set("a an the is are was do does how what when where who i we my our of to in on for and or can be it many much get with".split())
FALLBACK = "I don't have information on that."
def toks(s): return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

class Index:
    def __init__(self, folder="docs", size=80, overlap=20):
        self.chunks = []
        for f in sorted(pathlib.Path(folder).glob("*.txt")):
            w = f.read_text(encoding="utf-8").split()
            for i in range(0, len(w), size-overlap):
                self.chunks.append({"source": f.name, "page": 1, "text": " ".join(w[i:i+size])})
                if i+size >= len(w): break
        self.tok = [toks(c["text"]) for c in self.chunks]
        self.vec = TfidfVectorizer(analyzer=toks); self.mat = self.vec.fit_transform([c["text"] for c in self.chunks])

    def search(self, q, k=3):
        qt = set(toks(q))
        if not qt: return []
        N = len(self.tok); avg = sum(map(len, self.tok))/N; bm = [0.0]*N
        for t in qt:
            df = sum(t in d for d in self.tok); idf = math.log(1+(N-df+.5)/(df+.5))
            for i, d in enumerate(self.tok):
                tf = Counter(d)[t]; bm[i] += idf*tf*2.5/(tf+1.5*(.25+.75*len(d)/avg))
        cos = (self.mat @ self.vec.transform([q]).T).toarray().ravel()
        score = Counter()
        for scores in (bm, cos):
            for rank, i in enumerate(sorted(range(N), key=lambda i: -scores[i])):
                if scores[i] > 0: score[i] += 1/(60+rank+1)
        # keep only chunks covering at least half of the question's terms
        return [{**self.chunks[i], "score": round(s, 4)} for i, s in score.most_common()
                if len(qt & set(self.tok[i]))/len(qt) >= .5][:k]

    def answer(self, q):
        hit = self.search(q, 1)
        if not hit: return FALLBACK
        sents = re.split(r"(?<=[.!?])\s+", hit[0]["text"])
        best = max(sents, key=lambda s: len(set(toks(s)) & set(toks(q))))
        return f"{best} [Source: {hit[0]['source']}, Page {hit[0]['page']}]"
