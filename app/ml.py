"""Data cleaning, charts and models. Data is synthetic: replace make_raw() with real loaders."""
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import f1_score, roc_auc_score, r2_score, confusion_matrix, silhouette_score
from sklearn.cluster import KMeans

NUM, CAT = ["tenure_months", "monthly_spend", "tickets"], ["plan"]

def make_raw(n=800, seed=7):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"customer_id": np.arange(1, n+1), "tenure_months": r.integers(1, 72, n),
        "monthly_spend": r.normal(80, 25, n).clip(10).round(2), "tickets": r.poisson(2, n),
        "plan": r.choice(["basic", "pro", "enterprise"], n)})
    z = -0.06*d.tenure_months + 0.7*d.tickets + 0.8*(d.plan == "basic") - 0.3
    d["churn"] = (r.random(n) < 1/(1+np.exp(-z))).astype(int)
    d["revenue"] = (d.monthly_spend*12 + d.tenure_months*3 + r.normal(0, 60, n)).round(2)
    d.loc[r.choice(n, 40, False), "monthly_spend"] = np.nan
    return pd.concat([d, d.head(15)], ignore_index=True)

def clean(d):
    d = d.drop_duplicates("customer_id").copy()
    for c in NUM: d[c] = pd.to_numeric(d[c], errors="coerce")
    return d  # imputation happens inside the pipeline, fitted on train only

def prep():
    return ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
                              ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])

TICKETS = {"billing": ["I was charged twice on my invoice", "refund the payment please", "wrong amount billed this month", "invoice shows an extra charge"],
    "technical": ["the app crashes on login", "error 500 when uploading a file", "dashboard is not loading", "the sync is broken and slow"],
    "account": ["reset my password", "cannot access my account", "change the email on my profile", "add a new user to our account"],
    "cancellation": ["please cancel my subscription", "we want to close the contract", "stop the renewal", "I want to leave the service"]}

class Models:
    def __init__(self):
        d = clean(make_raw()); X = d[NUM+CAT]
        tr, te = train_test_split(d.index, test_size=.25, random_state=1, stratify=d.churn)
        cands = {"logistic": LogisticRegression(max_iter=1000), "forest": RandomForestClassifier(200, max_depth=5, random_state=1)}
        pipes = {k: make_pipeline(prep(), m) for k, m in cands.items()}
        cv = {k: cross_val_score(p, X.loc[tr], d.churn[tr], cv=5, scoring="roc_auc").mean() for k, p in pipes.items()}
        best = max(cv, key=cv.get)  # chosen on training folds only
        self.churn = pipes[best].fit(X.loc[tr], d.churn[tr])
        self.rev = make_pipeline(prep(), Ridge()).fit(X.loc[tr], d.revenue[tr])
        self.seg = make_pipeline(prep(), KMeans(3, n_init=10, random_state=1)).fit(X.loc[tr])
        p = self.churn.predict(X.loc[te])
        self.metrics = {"data": "synthetic", "churn_model": best, "cv_auc": round(float(cv[best]), 3),
            "test_f1": round(f1_score(d.churn[te], p), 3),
            "test_auc": round(roc_auc_score(d.churn[te], self.churn.predict_proba(X.loc[te])[:, 1]), 3),
            "confusion": confusion_matrix(d.churn[te], p).tolist(),
            "revenue_r2": round(r2_score(d.revenue[te], self.rev.predict(X.loc[te])), 3),
            "silhouette": round(float(silhouette_score(self.seg[0].transform(X.loc[te]), self.seg.predict(X.loc[te]))), 3)}
        texts = [t for v in TICKETS.values() for t in v]; y = [k for k, v in TICKETS.items() for _ in v]
        self.ticket = make_pipeline(TfidfVectorizer(), LogisticRegression(alpha=0.1)).fit(texts, y)
        self.data = d

    def predict_churn(self, row):
        X = pd.DataFrame([row])[NUM+CAT]
        return {"churn_probability": round(float(self.churn.predict_proba(X)[0, 1]), 3),
                "annual_revenue": round(float(self.rev.predict(X)[0]), 2), "segment": int(self.seg.predict(X)[0])}

    def predict_ticket(self, text):
        low = text.lower()
        urgent = bool(re.search(r"\b(urgent|immediately|asap|crash\w*|twice|cannot)\b", low))
        neg = bool(re.search(r"\b(wrong|angry|crash\w*|broken|error|cancel|twice|cannot|not)\b", low))
        cat = str(self.ticket.predict([text])[0])
        return {"category": cat, "priority": "high" if urgent else "normal", "sentiment": "negative" if neg else "neutral",
            "intent": {"billing": "resolve_charge", "technical": "report_fault", "account": "manage_access", "cancellation": "cancel"}[cat],
            "entities": {"money": re.findall(r"(?:₹|\$|Rs\.?\s?)\s?\d[\d,]*(?:\.\d+)?", text),
                         "dates": re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b", text),
                         "names": re.findall(r"(?:I am|my name is|Mr\.|Ms\.)\s+([A-Z][a-z]+)", text)}}

def charts(d, out="charts"):
    import os; os.makedirs(out, exist_ok=True)
    plots = {"spend_hist": ("Monthly spend", "Spend", "Customers", lambda: plt.hist(d.monthly_spend.dropna(), 25)),
        "churn_by_plan": ("Churn rate by plan", "Plan", "Rate", lambda: plt.bar(*zip(*d.groupby("plan").churn.mean().items()))),
        "tenure_revenue": ("Tenure vs revenue", "Months", "Revenue", lambda: plt.scatter(d.tenure_months, d.revenue, s=8)),
        "churn_by_tenure": ("Churn by tenure year", "Year", "Rate", lambda: plt.plot(d.groupby(d.tenure_months//12).churn.mean())),
        "tickets_bar": ("Customers by ticket count", "Tickets", "Customers", lambda: plt.bar(*zip(*d.tickets.value_counts().items())))}
    for name, (t, x, y, f) in plots.items():
        plt.figure(); f(); plt.title(t); plt.xlabel(x); plt.ylabel(y); plt.savefig(f"{out}/{name}.png"); plt.close()

if __name__ == "__main__":
    m = Models(); charts(m.data); print(m.metrics)
