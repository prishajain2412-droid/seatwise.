"""
SeatWise - AI-assisted elective bidding for universities (working prototype)
BAI 552 AI and Business Models

Student signs in -> describes interests -> AI matches electives, forecasts the credits
each one will need and plans the bids -> student submits -> university closes the round
-> seats are allocated -> student gets an outcome with a reason -> the result is stored
and the models retrain on it.

Storage: SQLite. Models: scikit-learn. No paid API and no key needed.
"""
import hashlib, html, os, re, secrets, sqlite3, tempfile, threading
from datetime import datetime, timezone

import gradio as gr
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB = os.environ.get("SEATWISE_DB", "seatwise.db")
BUDGET, MAX_BIDS, MAX_SEATS = 1000, 5, 3
PAST_ROUNDS = 12
LOCK = threading.RLock()

GOALS = ["Consulting & strategy", "Marketing & brand", "Finance & investment",
         "Data & technology", "Start-up or family business", "Media & entertainment"]
AREAS = ["strategy", "marketing", "finance", "data", "venture", "media"]
TERMS = ["Spring 2021", "Autumn 2021", "Spring 2022", "Autumn 2022", "Spring 2023", "Autumn 2023",
         "Spring 2024", "Autumn 2024", "Spring 2025", "Autumn 2025", "Spring 2026", "Autumn 2026"]
SLOTS = ["Mon 9:00", "Mon 14:00", "Tue 11:00", "Wed 14:00", "Thu 11:00", "Thu 16:00", "Fri 9:00", "Fri 15:00"]
SLOT_APPEAL = {"Mon 9:00": -.25, "Mon 14:00": .1, "Tue 11:00": .25, "Wed 14:00": .2,
               "Thu 11:00": .2, "Thu 16:00": 0, "Fri 9:00": -.3, "Fri 15:00": -.4}

# id, title, area, workload 1-5, description used by the matching model
COURSES = [
 ("C01", "Brand Management", "marketing", 2, "Build and grow consumer brands: positioning, brand identity, fashion and beauty branding, advertising campaigns, packaging, customer loyalty."),
 ("C02", "Digital Marketing & Social Media", "marketing", 2, "Run Instagram, TikTok and YouTube campaigns, content creation, influencer marketing, SEO, paid ads, social media analytics."),
 ("C03", "Consumer Psychology", "marketing", 3, "Why people buy: behaviour, emotion, persuasion, nudges, shopping habits, surveys and experiments."),
 ("C04", "Corporate Finance", "finance", 4, "Valuation, capital structure, cost of capital, dividends, financial modelling in Excel, mergers."),
 ("C05", "Investment & Portfolio Management", "finance", 4, "Stocks, bonds, mutual funds, risk and return, trading strategies, wealth management, portfolio building."),
 ("C06", "FinTech & Digital Payments", "finance", 3, "Digital banking, payments, crypto and blockchain, lending apps, regulation of financial technology."),
 ("C07", "Business Analytics with Python", "data", 4, "Coding in Python, data cleaning, statistics, dashboards, regression, machine learning basics for managers."),
 ("C08", "AI for Managers", "data", 3, "Generative AI tools, automation, prompts, AI strategy, ethics and how companies use artificial intelligence."),
 ("C09", "Product Management", "data", 3, "Design and launch apps and software: user research, roadmaps, prototypes, UX, working with engineers."),
 ("C10", "Strategy Consulting Lab", "strategy", 4, "Solve live client cases: problem solving, frameworks, market entry, slide writing, presenting to a board."),
 ("C11", "Negotiation & Influence", "strategy", 2, "Deal making, conflict resolution, sales conversations, communication, persuasion and leadership."),
 ("C12", "International Business", "strategy", 3, "Global trade, expanding abroad, emerging markets, culture, supply chains and export strategy."),
 ("C13", "Entrepreneurship & New Ventures", "venture", 3, "Start your own company: business ideas, lean start-up, pitching to investors, funding and early customers."),
 ("C14", "Family Business Management", "venture", 2, "Running and growing a family firm: succession, governance, professionalising, next generation, small business."),
 ("C15", "Media & Entertainment Business", "media", 2, "Film, music, streaming, celebrity and talent management, content rights, production houses."),
 ("C16", "Sports & Events Management", "media", 2, "Sponsorship, sports marketing, leagues, live events, fan engagement, ticketing and venue operations."),
]
C = {c[0]: dict(id=c[0], title=c[1], area=c[2], workload=c[3], desc=c[4]) for c in COURSES}
CIDS = list(C)
TITLE2ID = {v["title"]: k for k, v in C.items()}

# ------------------------------------------------------------------ database
SCHEMA = """
CREATE TABLE IF NOT EXISTS students(
  student_id TEXT PRIMARY KEY, pin_hash TEXT, role TEXT NOT NULL DEFAULT 'student',
  goal TEXT, interests TEXT, consent_at TEXT, is_simulated INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS courses(
  course_id TEXT PRIMARY KEY, title TEXT NOT NULL, area TEXT NOT NULL, workload INTEGER, description TEXT);
CREATE TABLE IF NOT EXISTS rounds(
  round_id INTEGER PRIMARY KEY, label TEXT NOT NULL, status TEXT NOT NULL, closed_at TEXT);
CREATE TABLE IF NOT EXISTS offerings(
  round_id INTEGER REFERENCES rounds, course_id TEXT REFERENCES courses,
  seats INTEGER NOT NULL, slot TEXT NOT NULL, rating REAL, PRIMARY KEY(round_id, course_id));
CREATE TABLE IF NOT EXISTS bids(
  round_id INTEGER REFERENCES rounds, student_id TEXT REFERENCES students, course_id TEXT REFERENCES courses,
  credits INTEGER NOT NULL CHECK(credits > 0), preference INTEGER NOT NULL, placed_at TEXT,
  PRIMARY KEY(round_id, student_id, course_id));
CREATE TABLE IF NOT EXISTS allocations(
  round_id INTEGER REFERENCES rounds, student_id TEXT REFERENCES students, course_id TEXT REFERENCES courses,
  outcome TEXT NOT NULL, reason TEXT, PRIMARY KEY(round_id, student_id, course_id));
CREATE TABLE IF NOT EXISTS round_results(
  round_id INTEGER REFERENCES rounds, course_id TEXT REFERENCES courses,
  bidders INTEGER, seats INTEGER, clearing_price INTEGER,
  forecast_bidders REAL, forecast_price REAL, PRIMARY KEY(round_id, course_id));
CREATE TABLE IF NOT EXISTS model_runs(
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT, training_rows INTEGER,
  price_mae REAL, price_mae_baseline REAL, demand_mae REAL, demand_mae_baseline REAL, win_accuracy REAL);
CREATE TABLE IF NOT EXISTS audit_log(
  log_id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, actor TEXT, action TEXT, detail TEXT);
"""

def now(): return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def con():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    return c

def q(sql, args=()):
    with LOCK:
        c = con()
        try: return pd.read_sql_query(sql, c, params=args)
        finally: c.close()

def run(sql, args=(), many=False):
    with LOCK:
        c = con()
        try:
            (c.executemany if many else c.execute)(sql, args)
            c.commit()
        finally: c.close()

def log(actor, action, detail=""):
    run("INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)", (now(), actor, action, detail))

def pin_hash(sid, pin): return hashlib.pbkdf2_hmac("sha256", str(pin).encode(), sid.encode(), 60_000).hex()

def current_round():
    return q("SELECT * FROM rounds ORDER BY round_id DESC LIMIT 1").iloc[0]

# ------------------------------------------------------------------ allocation engine (rules, not AI)
def allocate(bids, seats, slots, seed):
    """Highest bid wins until a course is full. Equal bids are split by a seeded lottery, never by
    who clicked first. A student gets at most MAX_SEATS courses and never two in the same slot."""
    rng = np.random.default_rng(seed)
    b = bids.copy()
    b["lot"] = rng.random(len(b))
    b = b.sort_values(["credits", "preference", "lot"], ascending=[False, True, True])
    left, mine, rows, last_win, refused = dict(seats), {}, [], {}, set()
    for r in b.itertuples():
        have = mine.setdefault(r.student_id, [])
        clash = next((x for x in have if slots[x] == slots[r.course_id]), None)
        if len(have) >= MAX_SEATS:
            out = ("released", f"You already had {MAX_SEATS} electives, so this bid was released.")
        elif clash:
            out = ("released", f"Clashes with {C[clash]['title']} ({slots[clash]}), which you had already won with a higher bid.")
        elif left[r.course_id] > 0:
            left[r.course_id] -= 1; have.append(r.course_id); last_win[r.course_id] = r.credits
            out = ("won", "")
        else:
            refused.add(r.course_id); out = ("lost", "")
        rows.append([r.student_id, r.course_id, r.credits, *out])
    price = {c: int(last_win.get(c, 0)) if c in refused else 0 for c in seats}
    res = pd.DataFrame(rows, columns=["student_id", "course_id", "credits", "outcome", "reason"])
    won = res.outcome.eq("won")
    res.loc[won, "reason"] = [f"Your {r.credits} credits met the final price of {price[r.course_id]}." if price[r.course_id]
                              else "Every bidder got a seat, so any bid was enough." for r in res[won].itertuples()]
    lost = res.outcome.eq("lost")
    res.loc[lost, "reason"] = [f"Full. The last seat went for {price[r.course_id]} credits and you bid {r.credits}."
                               + (" Equal bids were settled by lottery." if r.credits == price[r.course_id] else "")
                               for r in res[lost].itertuples()]
    return res, price, left

# ------------------------------------------------------------------ simulated history (clearly labelled)
def affinity(goal, area):
    g = GOALS.index(goal); a = AREAS.index(area)
    if ["strategy", "marketing", "finance", "data", "venture", "media"][g] == area: return 1.6
    near = {(0, "finance"): .7, (0, "data"): .6, (1, "media"): .9, (1, "venture"): .4, (2, "data"): .6, (2, "strategy"): .5,
            (3, "venture"): .5, (3, "strategy"): .4, (4, "marketing"): .7, (4, "finance"): .5, (4, "strategy"): .5, (5, "marketing"): 1.0}
    return near.get((g, area), 0)

def simulate_bids(rid, offer, trend, n, mix, last_price, rng):
    """Simulated students choose by goal, rating, slot, workload, trend and personal taste, then split credits."""
    studs, rows = [], []
    for i in range(n):
        sid = f"SIM-{rid:02d}-{i:03d}"; goal = GOALS[rng.choice(6, p=mix)]
        studs.append((sid, None, "student", goal, None, None, 1))
        u = {}
        for o in offer.itertuples():
            c = C[o.course_id]
            u[o.course_id] = (affinity(goal, c["area"]) + .9 * (o.rating - 3.8) + SLOT_APPEAL[o.slot]
                              - .12 * (c["workload"] - 3) + trend[o.course_id] + rng.normal(0, .55))
        picks = sorted(u, key=u.get, reverse=True)[:int(rng.integers(3, 6))]
        w = np.exp(np.array([u[p] for p in picks]) * .9); w = w / w.sum()
        guess = np.array([last_price.get(p, 200) for p in picks], float) + 60
        raw = .6 * w * BUDGET + .4 * guess
        raw = raw / raw.sum() * BUDGET * rng.uniform(.93, 1)
        for k, (p, v) in enumerate(zip(picks, raw)):
            rows.append((rid, sid, p, max(10, int(v // 10 * 10)), k + 1, now()))
    return studs, rows

def make_round(rid, label, rng, status, carry):
    """Creates the offer for a term plus a simulated cohort that bids in it."""
    offer = pd.DataFrame([(rid, c, int(rng.choice([15, 20, 25, 30, 35])), SLOTS[rng.integers(len(SLOTS))],
                           round(float(np.clip(carry["rating"][c] + rng.normal(0, .12), 2.8, 4.9)), 1)) for c in CIDS],
                         columns=["round_id", "course_id", "seats", "slot", "rating"])
    for c in CIDS:
        carry["trend"][c] = .75 * carry["trend"][c] + rng.normal(0, .18)
        carry["rating"][c] = .8 * carry["rating"][c] + .2 * offer.set_index("course_id").rating[c]
    carry["mix"] = np.clip(carry["mix"] + rng.normal(0, .025, 6), .06, None); carry["mix"] /= carry["mix"].sum()
    n = int(rng.integers(115, 165))
    studs, bids = simulate_bids(rid, offer, carry["trend"], n, carry["mix"], carry["price"], rng)
    run("INSERT INTO rounds VALUES(?,?,?,NULL)", (rid, label, status))
    run("INSERT INTO offerings VALUES(?,?,?,?,?)", offer.values.tolist(), many=True)
    run("INSERT INTO students VALUES(?,?,?,?,?,?,?)", studs, many=True)
    run("INSERT INTO bids VALUES(?,?,?,?,?,?)", bids, many=True)

CARRY = {}
def settle(rid):
    """Closes a round: allocates, gives a safety-net seat to anyone left with nothing, stores everything."""
    bids = q("SELECT * FROM bids WHERE round_id=?", (int(rid),))
    off = q("SELECT * FROM offerings WHERE round_id=?", (int(rid),)).set_index("course_id")
    res, price, left = allocate(bids, off.seats.to_dict(), off.slot.to_dict(), seed=1000 + int(rid))
    winners = set(res[res.outcome == "won"].student_id)
    goals = q("SELECT student_id, goal, interests FROM students WHERE student_id IN (SELECT student_id FROM bids WHERE round_id=?)", (int(rid),))
    extra = []
    for s in goals.itertuples():
        if s.student_id in winners: continue
        opts = [c for c in left if left[c] > 0 and not ((res.student_id == s.student_id) & (res.course_id == c)).any()]
        if not opts: continue
        best = max(opts, key=lambda c: affinity(s.goal, C[c]["area"]) if s.goal in GOALS else 0)
        left[best] -= 1
        extra.append([s.student_id, best, 0, "safety net", "None of your bids won, so you were offered the closest open elective to your goal."])
    res = pd.concat([res, pd.DataFrame(extra, columns=res.columns)]) if extra else res
    run("INSERT OR REPLACE INTO allocations VALUES(?,?,?,?,?)",
        [(int(rid), r.student_id, r.course_id, r.outcome, r.reason) for r in res.itertuples()], many=True)
    cnt = bids.groupby("course_id").size()
    run("INSERT OR IGNORE INTO round_results(round_id,course_id) VALUES(?,?)", [(int(rid), c) for c in CIDS], many=True)
    run("UPDATE round_results SET bidders=?,seats=?,clearing_price=? WHERE round_id=? AND course_id=?",
        [(int(cnt.get(c, 0)), int(off.seats[c]), price[c], int(rid), c) for c in CIDS], many=True)
    run("UPDATE rounds SET status='closed', closed_at=? WHERE round_id=?", (now(), int(rid)))
    CARRY["price"] = price
    return res

# ------------------------------------------------------------------ AI models
class Brain:
    """1) text matching  2) price + demand forecasting  3) win probability  4) bid planning"""
    FEATS = ["seats", "rating", "workload", "slot_appeal", "eligible", "goal_fit", "last_price", "last_bidders", "avg_price", "avg_bidders",
             "fit_per_seat", "last_per_seat"]

    def __init__(self):
        docs = [f"{v['title']}. {v['title']}. {v['desc']}" for v in C.values()]
        self.word = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(docs)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 6), sublinear_tf=True).fit(docs)
        self.Dw, self.Dc = self.word.transform(docs), self.char.transform(docs)

    def features(self):
        off = q("SELECT o.*, r.status FROM offerings o JOIN rounds r USING(round_id)")
        res = q("SELECT * FROM round_results")
        mix = q("""SELECT b.round_id, s.goal, COUNT(DISTINCT s.student_id) n FROM students s
                   JOIN bids b USING(student_id) GROUP BY 1,2""")
        d = off.merge(res[["round_id", "course_id", "bidders", "clearing_price"]], how="left", on=["round_id", "course_id"])
        d["workload"] = d.course_id.map(lambda c: C[c]["workload"]); d["slot_appeal"] = d.slot.map(SLOT_APPEAL)
        el = mix.groupby("round_id").n.sum(); d["eligible"] = d.round_id.map(el)
        # past rounds only: share of bidders with goal g who bid on course c, averaged over earlier rounds
        share = q("""SELECT b.round_id, b.course_id, s.goal, COUNT(*) k FROM bids b JOIN students s USING(student_id)
                     JOIN rounds r USING(round_id) WHERE r.status='closed' GROUP BY 1,2,3""")
        m = mix.pivot_table(index="round_id", columns="goal", values="n", fill_value=0).reindex(columns=GOALS, fill_value=0)
        piv = share.pivot_table(index=["round_id", "course_id"], columns="goal", values="k", fill_value=0).reindex(columns=GOALS, fill_value=0)
        fit = []
        for r in d.itertuples():
            num = np.zeros(6); den = np.zeros(6)
            for p in range(max(1, r.round_id - 4), r.round_id):
                if p in m.index:
                    den += m.loc[p].values
                    if (p, r.course_id) in piv.index: num += piv.loc[(p, r.course_id)].values
            rate = np.divide(num, den, out=np.zeros(6), where=den > 0)
            fit.append(float((rate * m.loc[r.round_id].values).sum()) if r.round_id in m.index else np.nan)
        d["goal_fit"] = fit     # expected bidders given this term's mix of student goals
        d = d.sort_values(["course_id", "round_id"]); g = d.groupby("course_id")
        d["last_price"] = g.clearing_price.shift(1); d["last_bidders"] = g.bidders.shift(1)
        d["avg_price"] = g.clearing_price.transform(lambda s: s.shift(1).rolling(4, 1).mean())
        d["avg_bidders"] = g.bidders.transform(lambda s: s.shift(1).rolling(4, 1).mean())
        d["fit_per_seat"] = d.goal_fit / d.seats; d["last_per_seat"] = d.last_bidders / d.seats
        return d[d.round_id > 1]

    def new(self): return RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=.5, random_state=7)

    @staticmethod
    def spread(model, Xtr, ytr, X):
        """Price distribution for each course: how often each past course result shares a tree leaf with it."""
        Ltr, L = model.apply(Xtr), model.apply(X); y = np.asarray(ytr, float); order = np.argsort(y); out = []
        for row in L:
            same = Ltr == row; w = (same / same.sum(axis=0)).mean(axis=1)
            out.append((y[order], np.cumsum(w[order])))
        return out

    def train(self):
        d = self.features(); done = d[d.status == "closed"]
        ids = sorted(done.round_id.unique()); tests = ids[-5:]
        oof, dists = [], {}
        for t in tests:          # always train on earlier terms, test on the next one
            tr, te = done[done.round_id < t], done[done.round_id == t].copy()
            m = self.new().fit(tr[self.FEATS], tr.clearing_price); te["pp"] = m.predict(te[self.FEATS])
            for c, dist in zip(te.course_id, self.spread(m, tr[self.FEATS], tr.clearing_price, te[self.FEATS])): dists[(t, c)] = dist
            te["pd"] = self.new().fit(tr[self.FEATS], tr.bidders).predict(te[self.FEATS])
            oof.append(te)
        o = pd.concat(oof); self.oof = o
        self.hist = done
        self.price = self.new().fit(done[self.FEATS], done.clearing_price)
        self.demand = self.new().fit(done[self.FEATS], done.bidders)
        b = q("SELECT b.*, a.outcome FROM bids b JOIN allocations a USING(round_id,student_id,course_id)")
        b = b[b.round_id.isin(tests) & b.outcome.isin(["won", "lost"])].merge(o[["round_id", "course_id", "pp"]], on=["round_id", "course_id"])
        b["p"] = [self.win(r.credits, dists[(r.round_id, r.course_id)]) for r in b.itertuples()]
        self.win_test = b
        self.metrics = dict(rows=len(done), price_mae=float(abs(o.clearing_price - o.pp).mean()), price_base=float(abs(o.clearing_price - o.last_price).mean()),
                            dem_mae=float(abs(o.bidders - o.pd).mean()), dem_base=float(abs(o.bidders - o.last_bidders).mean()),
                            win_acc=float(((b.p > .5) == (b.outcome == "won")).mean()), always=float((b.outcome == "won").mean()),
                            over_acc=float(((o.pd > o.seats) == (o.bidders > o.seats)).mean()), tests=len(tests), bids=len(b))
        M = self.metrics
        run("INSERT INTO model_runs(trained_at,training_rows,price_mae,price_mae_baseline,demand_mae,demand_mae_baseline,win_accuracy) VALUES(?,?,?,?,?,?,?)",
            (now(), M["rows"], M["price_mae"], M["price_base"], M["dem_mae"], M["dem_base"], M["win_acc"]))
        sh = q("""SELECT s.goal, b.course_id, COUNT(*) k FROM bids b JOIN students s USING(student_id) JOIN rounds r USING(round_id)
                  WHERE r.status='closed' GROUP BY 1,2""").pivot_table(index="goal", columns="course_id", values="k", fill_value=0)
        self.peer = sh.reindex(index=GOALS, columns=CIDS, fill_value=0); self.peer = self.peer.div(self.peer.max(axis=1).replace(0, 1), axis=0)
        self.refresh()

    def refresh(self):
        """Forecast for the latest round (re-run when seats change)."""
        d = self.features(); f = d[d.round_id == d.round_id.max()].set_index("course_id").loc[CIDS].copy()
        f["price"] = np.maximum(0, self.price.predict(f[self.FEATS])); f["demand"] = self.demand.predict(f[self.FEATS])
        self.f = f
        self.dist = dict(zip(CIDS, self.spread(self.price, self.hist[self.FEATS], self.hist.clearing_price, f[self.FEATS])))

    def win(self, bid, dist):
        """Probability that the final price ends up at or below this bid, smoothed over nearby prices."""
        if bid <= 0: return 0.0
        y, cw = dist; pts = np.interp([bid - 20, bid - 10, bid, bid + 10], y + np.arange(len(y)) * 1e-6, cw, left=0, right=1)
        return float(np.clip(pts.mean(), .02, .98))

    def band(self, cid):
        y, cw = self.dist[cid]
        return float(y[min(np.searchsorted(cw, .1), len(y) - 1)]), float(y[min(np.searchsorted(cw, .9), len(y) - 1)])

    def match(self, goal, text):
        text = (text or "").strip()
        peer = self.peer.loc[goal].values if goal in GOALS else np.zeros(len(CIDS))
        if text:
            s = .5 * cosine_similarity(self.word.transform([text]), self.Dw)[0] + .5 * cosine_similarity(self.char.transform([text]), self.Dc)[0]
            s = s / s.max() if s.max() > 0 else s
            score = .7 * s + .3 * peer if s.max() > 0 else peer
        else: score = peer
        V = self.word.get_feature_names_out(); qv = self.word.transform([text]).toarray()[0]
        why = {}
        for i, c in enumerate(CIDS):
            hit = [V[j] for j in np.argsort(-(qv * self.Dw[i].toarray()[0]))[:3] if qv[j] * self.Dw[i, j] > 0]
            why[c] = ("matches " + ", ".join(hit)) if hit else (f"popular with {goal} students" if peer[i] > .6 else "related to what you wrote" if text else "")
        return pd.DataFrame({"course_id": CIDS, "score": score, "why": [why[c] for c in CIDS]}).sort_values("score", ascending=False)

    def plan(self, picks, slots):
        """Splits the budget to maximise preference-weighted chance of winning (dynamic programming, 10-credit steps)."""
        step = 10; n = BUDGET // step; wts = [1, .85, .7, .45, .3][:len(picks)]
        # a pick in the same slot as a higher preference is only a backup, so it should not take its credits
        wts = [w * (.1 if slots[c] in [slots[x] for x in picks[:i]] else 1) for i, (c, w) in enumerate(zip(picks, wts))]
        best = np.zeros(n + 1); choice = []
        for c, w in zip(picks, wts):
            p = np.array([0] + [w * self.win(k * step, self.dist[c]) for k in range(1, n + 1)])
            p = p - 1e-6 * np.arange(n + 1)                      # prefer not to waste credits
            p[0] = -9                                            # every chosen course gets a bid
            nb, ch = np.full(n + 1, -99.), np.zeros(n + 1, int)
            for t in range(n + 1):
                v = best[t - np.arange(t + 1)] + p[:t + 1]; ch[t] = int(v.argmax()); nb[t] = v.max()
            best = nb; choice.append(ch)
        t, out = n, []
        for ch in reversed(choice): out.append(int(ch[t]) * step); t -= ch[t]
        return out[::-1]

BRAIN = Brain()

def seed():
    with LOCK:
        if os.path.exists(DB): os.remove(DB)
        c = con(); c.executescript(SCHEMA); c.commit(); c.close()
        run("INSERT INTO courses VALUES(?,?,?,?,?)", COURSES, many=True)
        rng = np.random.default_rng(552)
        CARRY.clear(); CARRY.update(rating={c: float(rng.uniform(3.2, 4.6)) for c in CIDS}, trend={c: float(rng.normal(0, .3)) for c in CIDS},
                                    mix=np.array([.15, .22, .2, .15, .15, .13]), price={}, rng=rng)
        for i in range(PAST_ROUNDS):
            make_round(i + 1, TERMS[i] + " (simulated)", rng, "open", CARRY); settle(i + 1)
        make_round(PAST_ROUNDS + 1, "Spring 2027", rng, "open", CARRY)
        demo = [("DEMO1", "Marketing & brand", "fashion and beauty branding, Instagram content, influencer campaigns"),
                ("DEMO2", "Finance & investment", "stock market, valuation and fintech apps"),
                ("DEMO3", "Start-up or family business", "growing my family company and pitching to investors")]
        run("INSERT INTO students VALUES(?,?,?,?,?,?,0)", [(s, pin_hash(s, "1234"), "student", g, t, now()) for s, g, t in demo], many=True)
        run("INSERT INTO students VALUES('ADMIN',?,'admin',NULL,NULL,?,0)", (pin_hash("ADMIN", "2026"), now()))
        BRAIN.train(); log("system", "database created", f"{PAST_ROUNDS} simulated past terms")

# ------------------------------------------------------------------ presentation helpers
E = html.escape
def note(msg, kind="info"): return f"<div class='note {kind}'>{msg}</div>" if msg else ""

def bar(cid, bid):
    lo, hi = BRAIN.band(cid); top = 700
    x = lambda v: max(0, min(100, v / top * 100))
    tick = f"<i class='tick' style='left:{x(bid):.1f}%'></i>" if bid else ""
    return (f"<div class='scale' role='img' aria-label='Likely price {lo:.0f} to {hi:.0f} credits, your bid {bid}'>"
            f"<i class='band' style='left:{x(lo):.1f}%;width:{max(1.5, x(hi) - x(lo)):.1f}%'></i>{tick}</div>")

def chance(p): return "good" if p >= .7 else "mid" if p >= .4 else "low"

def match_cards(m, off):
    out = []
    for r in m.head(6).itertuples():
        c, o = C[r.course_id], off.loc[r.course_id]; f = BRAIN.f.loc[r.course_id]
        hot = f.demand > o.seats
        out.append(f"<article class='card'><header><h4>{E(c['title'])}</h4><b class='pct'>{r.score * 100:.0f}% match</b></header>"
                   f"<p class='why'>{E(r.why[:1].upper() + r.why[1:])}</p>"
                   f"<p class='meta'>{o.slot} &middot; {o.seats} seats &middot; rated {o.rating} &middot; workload {c['workload']}/5</p>"
                   f"<p class='need {'hot' if hot else ''}'>{'About ' + str(int(round(f.price, -1))) + ' credits needed' if f.price >= 30 else 'Likely to have space'}"
                   f"<span>{f.demand:.0f} expected for {o.seats} seats</span></p></article>")
    return "<div class='grid'>" + "".join(out) + "</div>"

def plan_cards(picks, bids, off):
    if not picks: return note("Pick up to five electives, favourite first, then ask for a plan.")
    rows = []
    slots = [off.slot[c] for c in picks]
    for i, (c, b) in enumerate(zip(picks, bids)):
        p = BRAIN.win(b, BRAIN.dist[c]); f = BRAIN.f.loc[c]; lo, hi = BRAIN.band(c)
        clash = [C[picks[j]]["title"] for j in range(len(picks)) if j != i and slots[j] == slots[i]]
        last = "had spare seats last term" if f.last_price == 0 else f"went for {f.last_price:.0f} last term"
        rows.append(f"<div class='row'><div class='rank'>{i + 1}</div><div class='body'><div class='top'><h4>{E(C[c]['title'])}</h4>"
                    f"<div class='nums'><span><b>{b}</b> credits</span><span class='chip {chance(p)}'>{p * 100:.0f}% chance</span></div></div>{bar(c, b)}"
                    f"<p class='meta'>Likely price {lo:.0f} to {hi:.0f} &middot; {last} &middot; {f.demand:.0f} bidders expected for {off.seats[c]} seats</p>"
                    + (f"<p class='warn'>Same slot as {E(', '.join(clash))}. You can only win one of them.</p>" if clash else "") + "</div></div>")
    tot = sum(bids)
    foot = f"<p class='total {'over' if tot > BUDGET else ''}'><b>{tot}</b> of {BUDGET} credits used{' - reduce your bids before submitting' if tot > BUDGET else ''}</p>"
    key = "<p class='key'><i class='kband'></i> likely price range <i class='ktick'></i> your bid</p>"
    return f"<div class='plan'>{key}{''.join(rows)}{foot}</div>"

def offers(rid): return q("SELECT * FROM offerings WHERE round_id=?", (int(rid),)).set_index("course_id")

def header_html():
    r = current_round(); n = q("SELECT COUNT(DISTINCT student_id) n FROM bids WHERE round_id=?", (int(r.round_id),)).n[0]
    return (f"<div class='mast'><div><h1>SeatWise</h1><p>Know what an elective will cost before you bid for it.</p></div>"
            f"<div class='status'><b>{E(r.label)}</b><span class='{r.status}'>{'Bidding open' if r.status == 'open' else 'Round closed'}</span><small>{n} students have bid</small></div></div>")

# ------------------------------------------------------------------ actions
def sign_in(sid, pin):
    sid = (sid or "").strip().upper(); d = q("SELECT * FROM students WHERE student_id=? AND is_simulated=0", (sid,))
    if d.empty or d.pin_hash[0] != pin_hash(sid, (pin or "").strip()):
        return None, note("That ID and PIN do not match. Try DEMO1 with PIN 1234.", "bad"), gr.update(), gr.update()
    log(sid, "signed in"); u = d.iloc[0]
    where = "Go to <b>University console</b>." if u.role == "admin" else "Go to <b>Plan my bids</b>."
    return dict(id=sid, role=u.role), note(f"Signed in as {sid}. {where}", "ok"), gr.update(value=u.goal or GOALS[0]), u.interests or ""

def sign_up(pin, consent):
    if not consent: return None, note("Please tick the consent box first. We only store a random ID, your goal, interests and bids.", "bad")
    if not re.fullmatch(r"\d{4,8}", (pin or "").strip()): return None, note("Choose a PIN of 4 to 8 digits.", "bad")
    sid = "T" + secrets.token_hex(2).upper()
    while not q("SELECT 1 FROM students WHERE student_id=?", (sid,)).empty: sid = "T" + secrets.token_hex(2).upper()
    run("INSERT INTO students VALUES(?,?,'student',NULL,NULL,?,0)", (sid, pin_hash(sid, pin.strip()), now())); log(sid, "account created with consent")
    return dict(id=sid, role="student"), note(f"Your ID is <b>{sid}</b>. Write it down, then go to <b>Plan my bids</b>.", "ok")

def delete_me(user):
    if not user or user["role"] != "student": return user, note("Sign in as a student first.", "bad")
    if user["id"].startswith("DEMO"): return user, note("Demo accounts are shared, so they cannot be deleted. Make a tester account to try this.", "bad")
    for t in ("bids", "allocations", "students"): run(f"DELETE FROM {t} WHERE student_id=?", (user["id"],))
    run("DELETE FROM audit_log WHERE actor=?", (user["id"],)); log("system", "student data erased on request")
    return None, note("Your account, bids and results have been erased.", "ok")

def need_student(user):
    return None if user and user["role"] == "student" else note("Sign in as a student first (tab 1).", "bad")

def do_match(user, goal, text):
    bad = need_student(user)
    if bad: return bad, gr.update()
    run("UPDATE students SET goal=?, interests=? WHERE student_id=?", (goal, (text or "")[:500], user["id"]))
    m = BRAIN.match(goal, text); off = offers(current_round().round_id)
    return match_cards(m, off), gr.update(choices=[C[c]["title"] for c in m.course_id], value=[])

def sliders(picks, bids):
    return [gr.update(visible=i < len(picks), label=C[picks[i]]["title"] if i < len(picks) else "", value=bids[i] if i < len(picks) else 0) for i in range(MAX_BIDS)]

def do_plan(user, titles):
    bad = need_student(user)
    if bad: return [bad] + [gr.update()] * MAX_BIDS + [""]
    picks = [TITLE2ID[t] for t in (titles or [])][:MAX_BIDS]
    if not picks: return [note("Choose at least one elective first.", "bad")] + sliders([], []) + [""]
    off = offers(current_round().round_id); bids = BRAIN.plan(picks, off.slot)
    return [plan_cards(picks, bids, off)] + sliders(picks, bids) + [""]

def recheck(titles, *vals):
    picks = [TITLE2ID[t] for t in (titles or [])][:MAX_BIDS]
    return plan_cards(picks, [int(v or 0) for v in vals[:len(picks)]], offers(current_round().round_id))

def submit(user, titles, *vals):
    bad = need_student(user)
    if bad: return bad, header_html()
    with LOCK:
        r = current_round()
        if r.status != "open": return note("This round is closed. Ask the university to open the next term.", "bad"), header_html()
        picks = [TITLE2ID[t] for t in (titles or [])][:MAX_BIDS]; bids = [int(v or 0) for v in vals[:len(picks)]]
        if not picks: return note("Choose your electives and get a plan first.", "bad"), header_html()
        if min(bids) <= 0: return note("Every elective needs at least a small bid. Remove the ones you do not want.", "bad"), header_html()
        if sum(bids) > BUDGET: return note(f"You have used {sum(bids)} credits. The limit is {BUDGET}.", "bad"), header_html()
        run("DELETE FROM bids WHERE round_id=? AND student_id=?", (int(r.round_id), user["id"]))
        run("INSERT INTO bids VALUES(?,?,?,?,?,?)", [(int(r.round_id), user["id"], c, b, i + 1, now()) for i, (c, b) in enumerate(zip(picks, bids))], many=True)
    log(user["id"], "bids submitted", f"{len(picks)} bids, {sum(bids)} credits")
    return note("Bids saved. You can change them until the round closes. Your outcome will appear in <b>My result</b>.", "ok"), header_html()

def my_result(user):
    bad = need_student(user)
    if bad: return bad
    d = q("""SELECT r.label, r.status, r.round_id, b.course_id, b.credits, b.preference, a.outcome, a.reason FROM bids b JOIN rounds r USING(round_id)
             LEFT JOIN allocations a USING(round_id,student_id,course_id) WHERE b.student_id=? ORDER BY r.round_id DESC, b.preference""", (user["id"],))
    if d.empty: return note("You have not submitted any bids yet.")
    net = q("SELECT a.*, r.label FROM allocations a JOIN rounds r USING(round_id) WHERE student_id=? AND outcome='safety net'", (user["id"],))
    out = []
    for rid, g in d.groupby("round_id", sort=False):
        if g.status.iloc[0] == "open":
            out.append(f"<h3>{E(g.label.iloc[0])}</h3>" + note("Bids received. The university has not closed this round yet. To test it, sign in as ADMIN and close the round."))
        else:
            out.append(f"<h3>{E(g.label.iloc[0])}: {int((g.outcome == 'won').sum())} of {len(g)} bids won</h3>")
        for x in g.itertuples():
            st = x.outcome or "waiting"; cls = {"won": "good", "lost": "low", "released": "mid"}.get(st, "wait")
            out.append(f"<div class='row'><div class='rank'>{x.preference}</div><div class='body'><div class='top'><h4>{E(C[x.course_id]['title'])}</h4><div class='nums'><span><b>{x.credits}</b> credits</span>"
                       f"<span class='chip {cls}'>{st.capitalize()}</span></div></div><p class='meta'>{E(x.reason or '')}</p></div></div>")
        for x in net[net.round_id == rid].itertuples():
            out.append(f"<div class='row'><div class='rank'>+</div><div class='body'><div class='top'><h4>{E(C[x.course_id]['title'])}</h4><span class='chip good'>Safety-net offer</span></div><p class='meta'>{E(x.reason)}</p></div></div>")
    return "<div class='plan'>" + "".join(out) + "</div>"

def is_admin(u): return bool(u and u["role"] == "admin")
DENY = note("Sign in as ADMIN (PIN 2026) to use this page.", "bad")

def forecast_table():
    r = current_round(); off = offers(r.round_id); f = BRAIN.f
    act = q("SELECT * FROM round_results WHERE round_id=?", (int(r.round_id),)).set_index("course_id") if r.status == "closed" else None
    rows = []
    for c in sorted(CIDS, key=lambda c: off.seats[c] - f.demand[c]):
        gap = f.demand[c] - off.seats[c]
        adv = f"Add {int(np.ceil(gap / 5) * 5)} seats" if gap > 5 else "Close to full, watch it" if gap > -3 else "Enough seats"
        row = {"Elective": C[c]["title"], "Seats": int(off.seats[c]), "Bidders (AI)": int(round(f.demand[c])), "Price (AI)": int(round(f.price[c], -1)), "Suggested action": adv}
        if act is not None: row |= {"Real bidders": int(act.bidders[c]), "Real price": int(act.clearing_price[c])}
        rows.append(row)
    return pd.DataFrame(rows)

def admin_view(user):
    if not is_admin(user): return DENY, pd.DataFrame(), gr.update()
    t = forecast_table(); short = int((t["Bidders (AI)"] > t["Seats"]).sum()); r = current_round()
    if r.status == "closed":
        m = float((t["Real bidders"] - t["Bidders (AI)"]).abs().mean()); msg = f"{E(r.label)} is closed. The demand forecast was off by {m:.1f} bidders per elective on average."
    else: msg = f"{short} of {len(t)} electives are forecast to have more bidders than seats. You can act on that before the round closes."
    return note(msg), t, gr.update(choices=list(t["Elective"]))

def set_seats(user, title, seats):
    if not is_admin(user): return DENY, pd.DataFrame(), gr.update()
    r = current_round()
    if r.status != "open" or not title: return (note("Pick an elective while the round is open.", "bad"),) + admin_view(user)[1:]
    run("UPDATE offerings SET seats=? WHERE round_id=? AND course_id=?", (int(seats), int(r.round_id), TITLE2ID[title]))
    log(user["id"], "seats changed", f"{title}: {int(seats)}"); BRAIN.refresh()
    return (note(f"{E(title)} now has {int(seats)} seats and the forecast has been updated.", "ok"),) + admin_view(user)[1:]

def close_round(user):
    if not is_admin(user): return DENY, pd.DataFrame(), gr.update(), header_html()
    with LOCK:
        r = current_round()
        if r.status != "open": return (note("This round is already closed. Open the next term to carry on.", "bad"),) + admin_view(user)[1:] + (header_html(),)
        BRAIN.refresh()
        run("INSERT OR REPLACE INTO round_results(round_id,course_id,forecast_bidders,forecast_price) VALUES(?,?,?,?)",
            [(int(r.round_id), c, float(BRAIN.f.demand[c]), float(BRAIN.f.price[c])) for c in CIDS], many=True)
        res = settle(r.round_id)
    n = res.student_id.nunique(); got = res[res.outcome.isin(["won", "safety net"])].student_id.nunique(); net = int((res.outcome == "safety net").sum())
    log(user["id"], "round closed", f"{n} students")
    msg = f"Seats allocated for {n} students. {got} got at least one elective, including {net} through the safety net. Students can now see their result and the reason for it."
    return (note(msg, "ok"),) + admin_view(user)[1:] + (header_html(),)

def next_round(user):
    if not is_admin(user): return DENY, pd.DataFrame(), gr.update(), header_html()
    with LOCK:
        r = current_round()
        if r.status == "open": return (note("Close the current round first.", "bad"),) + admin_view(user)[1:] + (header_html(),)
        before = BRAIN.metrics["rows"]; rid = int(r.round_id) + 1; s, y = r.label.split()[:2]
        label = f"Autumn {y}" if s == "Spring" else f"Spring {int(y) + 1}"
        make_round(rid, label, CARRY["rng"], "open", CARRY); BRAIN.train()
    log(user["id"], "next term opened", label)
    return (note(f"{label} is open. The models retrained on {BRAIN.metrics['rows']} course results, up from {before}.", "ok"),) + admin_view(user)[1:] + (header_html(),)

def reset_all(user):
    if not is_admin(user): return DENY, pd.DataFrame(), gr.update(), header_html()
    seed(); return (note("Demo data reset.", "ok"),) + admin_view(user)[1:] + (header_html(),)

TABLES = ["students", "courses", "rounds", "offerings", "bids", "allocations", "round_results", "model_runs", "audit_log"]
def data_view(user, table):
    if not is_admin(user): return DENY, pd.DataFrame()
    M = BRAIN.metrics
    h = (f"<div class='stats'><div><b>{M['price_mae']:.0f}</b><span>credits average error in the price forecast. Using last term's price: {M['price_base']:.0f}</span></div>"
         f"<div><b>{M['dem_mae']:.1f}</b><span>bidders average error in the demand forecast. Using last term's count: {M['dem_base']:.1f}</span></div>"
         f"<div><b>{M['win_acc'] * 100:.0f}%</b><span>of win or lose predictions correct on {M['bids']:,} bids. Always saying 'win': {M['always'] * 100:.0f}%</span></div></div>"
         f"<p class='meta'>Tested on the last {M['tests']} terms, each predicted using earlier terms only. Trained on {M['rows']} course results. Past terms are simulated, so these figures show that the method works, not real-world accuracy.</p>")
    d = q(f"SELECT * FROM {table if table in TABLES else 'bids'} ORDER BY rowid DESC LIMIT 200")
    if "pin_hash" in d: d["pin_hash"] = d.pin_hash.map(lambda x: "hidden" if x else "")
    return h, d

def export_db(user):
    """A copy without PIN hashes."""
    if not is_admin(user): return None
    out = os.path.join(tempfile.mkdtemp(), "seatwise_export.db")
    with LOCK: src = con(); dst = sqlite3.connect(out); src.backup(dst); src.close()
    dst.execute("UPDATE students SET pin_hash=NULL"); dst.commit(); dst.close()
    return out

# ------------------------------------------------------------------ interface
CSS = """
:root,.dark{--ink:#17212b;--mut:#566573;--line:#d9e0e6;--pine:#0f5c4d;--pale:#e3f0ec;--sun:#f2b632}
.gradio-container{max-width:1080px!important;width:100%!important;margin:auto!important}.gradio-container main{width:100%!important}table{font-family:inherit!important}th,td,td *{font-family:inherit!important;font-size:14px!important}@media(max-width:640px){.status{text-align:left}}
.mast{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap;background:var(--pine);color:#fff;border-radius:10px;padding:28px 30px}
.mast h1{font-size:34px;line-height:1.1;margin:0;color:#fff;font-weight:700}.mast p{margin:6px 0 0;color:#d5e8e2;font-size:16px}
.status{display:grid;gap:3px;text-align:right}.status b{color:#fff}.status span{font-weight:600;color:var(--sun)}.status small{color:#d5e8e2;font-size:13px}
.note{padding:12px 16px;border-radius:8px;background:#eef2f5;color:var(--ink);font-size:15px}.note.ok{background:var(--pale);color:#0b473b}.note.bad{background:#fbe9e5;color:#8c2f1b}.note b{color:inherit}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:10px;padding:16px;background:#fff;display:flex;flex-direction:column;gap:6px}
.card header{display:flex;justify-content:space-between;gap:10px;align-items:baseline}.card h4,.row h4{margin:0;font-size:16px;color:var(--ink);font-weight:650}
.pct{color:var(--pine);font-size:14px;white-space:nowrap}.card p,.row p{margin:0}.why{font-size:14px;color:var(--ink)}.meta{font-size:13.5px;color:var(--mut)}
.need{margin-top:auto!important;padding-top:8px;border-top:1px solid var(--line);font-weight:650;font-size:14px;color:var(--pine);display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}.need.hot{color:#8a5a00}.need span{font-weight:400;color:var(--mut);font-size:13px}
.plan,.grid{padding-top:4px}.plan h3{font-size:18px;margin:14px 0 4px;color:var(--ink)}.row{display:flex;gap:14px;padding:16px 0;border-bottom:1px solid var(--line)}.rank{width:28px;height:28px;border-radius:50%;background:var(--pale);color:var(--pine);font-weight:700;display:grid;place-items:center;flex:none}
.body{flex:1;min-width:0;display:grid;gap:8px}.top{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:center}.nums{display:flex;gap:12px;align-items:center;color:var(--ink)}
.chip{padding:3px 10px;border-radius:6px;font-weight:650;font-size:13.5px;background:#eef2f5;color:var(--ink)}.chip.good{background:var(--pale);color:#0b473b}.chip.mid{background:#fdf2d5;color:#6d4a00}.chip.low{background:#fbe9e5;color:#8c2f1b}
.scale{position:relative;height:12px;background:#edf1f4;border-radius:6px}.band{position:absolute;top:0;height:12px;background:#f4cf7a;border-radius:6px}.tick{position:absolute;top:-4px;width:4px;height:20px;margin-left:-2px;background:var(--pine);border-radius:2px}
.key{font-size:13px;color:var(--mut);display:flex;align-items:center;gap:8px;margin:0}.kband{width:24px;height:10px;background:#f4cf7a;border-radius:5px}.ktick{width:4px;height:16px;background:var(--pine);border-radius:2px;margin-left:10px}
.warn{color:#8c2f1b!important;font-size:13.5px}.total{font-size:16px;margin:14px 0 0;color:var(--ink)}.total.over,.total.over b{color:#8c2f1b}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:20px;margin-bottom:10px}.stats b{display:block;font-size:30px;color:var(--pine)}.stats span{font-size:14px;color:var(--mut)}
"""
THEME = gr.themes.Base(primary_hue=gr.themes.Color("#e3f0ec", "#cfe5de", "#a8d0c5", "#79b5a6", "#439583", "#1d7663", "#0f5c4d", "#0c4a3e", "#093a31", "#072d26", "#041a16"),
                       neutral_hue="slate", font=[gr.themes.Font(f) for f in ("Source Sans 3", "Segoe UI", "system-ui", "sans-serif")],
                       font_mono=[gr.themes.Font(f) for f in ("Source Sans 3", "Segoe UI", "system-ui", "sans-serif")])
LIGHT = "() => { document.body.classList.remove('dark') }"

def build():
    with gr.Blocks(title="SeatWise - elective bidding") as demo:
        user = gr.State(None); head = gr.HTML(header_html, padding=False)
        with gr.Tabs():
            with gr.Tab("1. Sign in"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Sign in\nTest logins: **DEMO1**, **DEMO2** or **DEMO3** with PIN **1234**. University view: **ADMIN** with PIN **2026**.")
                        sid = gr.Textbox(label="ID", value="DEMO1"); pin = gr.Textbox(label="PIN", type="password", value="1234")
                        b_in = gr.Button("Sign in", variant="primary")
                    with gr.Column():
                        gr.Markdown("### New here?\nYou get a random ID. Please do not type your name or anything private.")
                        pin2 = gr.Textbox(label="Choose a PIN (4 to 8 digits)", type="password")
                        ok = gr.Checkbox(label="I agree that my goal, interests and bids are stored for this student project and used to train the forecast. I can erase them at any time.")
                        b_up = gr.Button("Create tester account"); b_del = gr.Button("Erase my data", variant="stop", size="sm")
                s_msg = gr.HTML(padding=False)
            with gr.Tab("2. Plan my bids"):
                gr.Markdown("### Tell us what you want\nYou have **1,000 credits** and can win up to **three** electives.")
                with gr.Row():
                    goal = gr.Dropdown(GOALS, value=GOALS[1], label="Career goal"); text = gr.Textbox(label="Interests, in your own words", placeholder="e.g. fashion branding and Instagram content", scale=2, max_length=500)
                b_m = gr.Button("Find my electives", variant="primary"); cards = gr.HTML(padding=False)
                pick = gr.Dropdown([C[c]["title"] for c in CIDS], multiselect=True, max_choices=MAX_BIDS, label="Choose up to five, favourite first")
                b_p = gr.Button("Plan my credits", variant="primary"); plan = gr.HTML(padding=False)
                sl = [gr.Slider(0, BUDGET, step=10, visible=False, label="") for _ in range(MAX_BIDS)]
                b_s = gr.Button("Submit my bids", variant="primary"); p_msg = gr.HTML(padding=False)
            with gr.Tab("3. My result") as t_res:
                b_r = gr.Button("Refresh"); res = gr.HTML(padding=False)
            with gr.Tab("4. University console") as t_adm:
                a_msg = gr.HTML(padding=False); tab = gr.Dataframe(interactive=False, column_widths=["280px", "75px", "110px", "95px", "185px", "115px", "95px"], max_height=640)
                with gr.Row(equal_height=True):
                    a_c = gr.Dropdown([C[c]["title"] for c in CIDS], label="Change seats for"); a_n = gr.Number(label="Seats", value=40, precision=0, minimum=1, maximum=300); b_seat = gr.Button("Update seats")
                with gr.Row():
                    b_close = gr.Button("Close round and allocate seats", variant="primary"); b_next = gr.Button("Open next term and retrain"); b_reset = gr.Button("Reset demo data", variant="stop")
            with gr.Tab("5. Data and model") as t_data:
                stats = gr.HTML(padding=False); pickt = gr.Dropdown(TABLES, value="bids", label="Database table (latest 200 rows)"); raw = gr.Dataframe(interactive=False)
                b_x = gr.DownloadButton("Download the database (ADMIN only)")
        b_in.click(sign_in, [sid, pin], [user, s_msg, goal, text]); b_up.click(sign_up, [pin2, ok], [user, s_msg]); b_del.click(delete_me, user, [user, s_msg])
        b_m.click(do_match, [user, goal, text], [cards, pick]); b_p.click(do_plan, [user, pick], [plan, *sl, p_msg])
        for s in sl: s.input(recheck, [pick, *sl], plan, trigger_mode="always_last", show_progress="hidden")
        b_s.click(submit, [user, pick, *sl], [p_msg, head]); b_r.click(my_result, user, res); t_res.select(my_result, user, res)
        A = [a_msg, tab, a_c]; t_adm.select(admin_view, user, A); b_seat.click(set_seats, [user, a_c, a_n], A)
        b_close.click(close_round, user, A + [head]); b_next.click(next_round, user, A + [head]); b_reset.click(reset_all, user, A + [head])
        t_data.select(data_view, [user, pickt], [stats, raw]); pickt.change(data_view, [user, pickt], [stats, raw]); t_data.select(export_db, user, b_x)
        demo.load(None, js=LIGHT)
    return demo

seed()
demo = build()
if __name__ == "__main__":
    port = os.environ.get("PORT")          # set by hosts such as Render
    demo.launch(theme=THEME, css=CSS, share=bool(os.environ.get("SEATWISE_SHARE")),
                **({"server_name": "0.0.0.0", "server_port": int(port)} if port else {}))
