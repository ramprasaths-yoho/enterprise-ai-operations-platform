"""Rule-based Thought/Action/Observation agent. Write tools never run without approval."""
import re, json, sqlite3, time, uuid

INJECTION = re.compile(r"ignore (all |previous |the )*(instructions|rules)|system prompt|bypass|jailbreak", re.I)
def redact(s): return re.sub(r"[\w.+-]+@[\w-]+\.\w+", "[email]", re.sub(r"\b\d{10,16}\b", "[number]", s))
WRITE = {"send_email", "update_crm"}

class Agent:
    def __init__(self, models, index, db=":memory:"):
        self.m, self.ix = models, index
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.executescript("create table if not exists pending(id text primary key,tool text,args text,status text,created real);"
                              "create table if not exists audit(ts real,event text,detail text);")

    def log(self, e, d):
        self.db.execute("insert into audit values(?,?,?)", (time.time(), e, redact(json.dumps(d)))); self.db.commit()

    def customer(self, cid):
        r = self.m.data[self.m.data.customer_id == cid]
        return None if r.empty else json.loads(r.iloc[0].to_json())

    def plan(self, goal):
        g = goal.lower(); n = re.search(r"customer\s*#?(\d+)", g); cid = int(n[1]) if n else None
        if cid and re.search(r"churn|risk|revenue", g): yield "predict", {"customer_id": cid}
        elif cid: yield "query_db", {"customer_id": cid}
        if re.search(r"policy|refund|leave|sla|security", g): yield "search_docs", {"query": goal}
        if re.search(r"sales|total|summary", g): yield "report", {}
        if cid and re.search(r"email|mail", g): yield "send_email", {"customer_id": cid, "body": "Following up on your account."}
        if cid and re.search(r"update|crm", g): yield "update_crm", {"customer_id": cid, "note": "Follow-up required"}

    def tool(self, name, a):
        if name == "query_db": return self.customer(a["customer_id"]) or "customer not found"
        if name == "predict":
            c = self.customer(a["customer_id"])
            if not c: return "customer not found"
            if c["monthly_spend"] is None: c["monthly_spend"] = float("nan")
            return self.m.predict_churn(c)
        if name == "search_docs": return self.ix.answer(a["query"])
        if name == "report": return {"customers": len(self.m.data), "churned": int(self.m.data.churn.sum()), "revenue": round(float(self.m.data.revenue.sum()), 2)}
        return f"mock {name} executed"

    def run(self, goal):
        if INJECTION.search(goal):
            self.log("blocked", goal); return {"blocked": "Request looks like a prompt injection.", "steps": []}
        steps = []
        for name, args in list(self.plan(goal))[:15]:
            if "customer_id" in args and not self.customer(args["customer_id"]):
                obs = "customer not found"
            elif name in WRITE:
                aid = uuid.uuid4().hex[:10]
                self.db.execute("insert into pending values(?,?,?,?,?)", (aid, name, json.dumps(args), "pending", time.time()))
                obs = {"pending_action": aid}
            else:
                try: obs = self.tool(name, args)
                except Exception as e: obs = f"tool error: {e}"
            self.log(name, args); steps.append({"thought": f"I need {name}", "action": name, "args": args, "observation": obs})
        return {"steps": steps}

    def resolve(self, aid, approve):
        status = "approved" if approve else "rejected"
        # single conditional update, so an action cannot run twice; expires after 1 hour
        cur = self.db.execute("update pending set status=? where id=? and status='pending' and created>?", (status, aid, time.time()-3600))
        self.db.commit()
        if cur.rowcount != 1: return None
        tool, args = self.db.execute("select tool,args from pending where id=?", (aid,)).fetchone()
        result = self.tool(tool, json.loads(args)) if approve else "not executed"
        self.log(status, {"id": aid, "tool": tool}); return {"status": status, "result": result}
