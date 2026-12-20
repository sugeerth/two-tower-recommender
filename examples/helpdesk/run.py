"""Help-center search: route a customer's message to the article that solves it.

Text-to-text retrieval where the two sides speak different languages: the
customer writes "got charged twice wtf", the article is titled "Duplicate
charges and refunds". Keyword search struggles; a two-tower model trained on
past (ticket -> resolving article) pairs learns the mapping.

The product ("Ledgerly", invoicing software), tickets and articles are
fictional and generated here (seeded, offline). Each article has several ways
customers describe the problem; tickets combine them with filler, typos and
context, and are split 80/20 at random.

Run from the repo root::

    python examples/helpdesk/run.py      # ~20 s
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from two_tower import Recommender, RecommenderConfig  # noqa: E402
from two_tower.benchmark import TfidfScorer, compare, format_table, popularity_scorer, random_scorer  # noqa: E402

K = 3
# (id, category, title, body, ways customers describe it)
ARTICLES = [
    ("A01", "account", "Reset your password", "Use Forgot password on the sign-in page to get a reset link by email. Links expire after 30 minutes.",
     ["cant log in", "forgot my password", "locked out of my account", "login not working", "password wont work", "cant sign in"]),
    ("A02", "account", "Set up two-factor authentication", "Turn on 2FA under Settings > Security with an authenticator app or SMS codes.",
     ["want extra security", "how do i add 2fa", "authenticator app setup", "secure my account with a code", "turn on verification codes"]),
    ("A03", "account", "Recover access when you lose your 2FA device", "Use a backup code, or contact support with ID verification to reset 2FA.",
     ["lost my phone with the codes", "new phone authenticator gone", "cant get the verification code", "2fa device broken", "backup codes missing"]),
    ("A04", "account", "Change the account owner", "Owners can transfer ownership to an admin under Settings > Team > Owner.",
     ["boss left the company", "transfer the account to someone else", "make another person the owner", "previous owner quit"]),
    ("A05", "account", "Close your account and delete data", "Cancel the plan, export your data, then request deletion. Data is erased within 30 days.",
     ["delete everything", "close my account permanently", "remove all my data gdpr", "want to quit the service", "erase my information"]),
    ("A06", "billing", "Duplicate charges and refunds", "Pending duplicate authorisations drop off in 3-5 days. Confirmed duplicates are refunded automatically.",
     ["charged twice", "double payment on my card", "billed two times this month", "two identical charges", "got charged again"]),
    ("A07", "billing", "Update your payment method", "Go to Billing > Payment method to add or replace a card. The new card is used from the next invoice.",
     ["card expired", "change my credit card", "new card number", "payment details outdated", "switch the card on file"]),
    ("A08", "billing", "Why did my payment fail", "Failed payments are usually bank declines or expired cards. We retry 3 times over 7 days.",
     ["payment declined", "subscription payment didnt go through", "card was rejected", "failed renewal", "billing error message"]),
    ("A09", "billing", "Upgrade or downgrade your plan", "Change plans any time under Billing > Plan. Upgrades are prorated; downgrades apply next cycle.",
     ["need more seats", "move to the pro plan", "switch to a cheaper tier", "change my subscription level", "add more users to the plan"]),
    ("A10", "billing", "Get a VAT invoice or receipt", "Download receipts under Billing > History. Add your VAT ID in company details to show it on invoices.",
     ["need a receipt for accounting", "where is my invoice pdf", "add tax number to the bill", "vat id missing on receipt", "finance team wants receipts"]),
    ("A11", "billing", "Cancel your subscription", "Cancel under Billing > Plan. You keep access until the end of the paid period.",
     ["stop the monthly payments", "dont renew", "end my subscription", "stop billing me", "unsubscribe from paid plan"]),
    ("A12", "invoices", "Send an invoice to a client", "Create an invoice, add line items, then click Send. Clients get a link to view and pay.",
     ["how to bill my customer", "email an invoice", "send a bill to a client", "first invoice how", "get paid by a customer"]),
    ("A13", "invoices", "Set up recurring invoices", "Turn on Repeat in the invoice editor and choose the schedule. Each copy is sent automatically.",
     ["bill a client every month automatically", "monthly retainer invoice", "automatic repeating bill", "subscription billing for my customers"]),
    ("A14", "invoices", "Payment reminders for overdue invoices", "Enable automatic reminders under Settings > Reminders: before, on and after the due date.",
     ["client hasnt paid", "chase late payments", "customer is overdue", "nudge people who owe me", "remind clients to pay"]),
    ("A15", "invoices", "Customize invoice branding", "Add your logo, colours and footer text under Settings > Branding.",
     ["put my logo on the invoice", "change invoice colors", "invoices look generic", "add company branding", "custom invoice template"]),
    ("A16", "invoices", "Multi-currency invoices", "Pick the currency per client or per invoice. Exchange rates update daily.",
     ["bill in euros", "customer pays in a different currency", "foreign client pounds", "change currency on invoice", "usd and eur clients"]),
    ("A17", "invoices", "Edit or void a sent invoice", "Sent invoices can be edited until paid. To cancel, mark it Void; the number is kept for records.",
     ["made a mistake on an invoice", "wrong amount sent to client", "cancel an invoice i sent", "fix a typo after sending", "invoice sent by accident"]),
    ("A18", "payments", "Accept card payments online", "Connect a payment processor under Settings > Payments to add a Pay now button to invoices.",
     ["let clients pay by card", "add pay now button", "accept credit cards", "online payments for customers", "connect a payment processor"]),
    ("A19", "payments", "Payouts and when money arrives", "Card payments are paid out to your bank 2 business days after capture.",
     ["when do i get my money", "payout hasnt arrived", "funds not in my bank", "how long until deposit", "where is my payout"]),
    ("A20", "payments", "Record a manual payment", "Mark an invoice paid with Record payment for cash, cheque or bank transfer.",
     ["client paid by bank transfer", "got paid in cash", "mark invoice as paid", "cheque payment record", "paid outside the app"]),
    ("A21", "integrations", "Connect your accounting software", "Sync invoices and payments to your accounting tool under Integrations. Sync runs hourly.",
     ["sync with my accountant software", "export to bookkeeping", "integration with accounting", "connect my ledger tool", "accountant needs the data"]),
    ("A22", "integrations", "Import clients from a spreadsheet", "Upload a CSV with name, email and address columns under Clients > Import.",
     ["bulk add customers", "upload client list", "import contacts from excel", "move my clients over", "csv import"]),
    ("A23", "integrations", "Use the API and webhooks", "Create an API key under Developers. Webhooks notify your server when invoices are paid.",
     ["developer access", "api key", "build an integration", "get notified when invoice paid", "automate with code"]),
    ("A24", "reports", "Export reports for taxes", "Reports > Tax summary exports income and tax collected by period as CSV or PDF.",
     ["tax season", "need numbers for my accountant", "export income report", "yearly summary for taxes", "download sales tax totals"]),
    ("A25", "team", "Invite teammates and set roles", "Invite users under Settings > Team. Roles: admin, accountant (read-only billing) and member.",
     ["add my coworker", "give my accountant access", "invite a colleague", "team member permissions", "share account with staff"]),
    ("A26", "mobile", "Use the mobile app offline", "Drafts made offline sync when you reconnect. Sending requires a connection.",
     ["app doesnt work without internet", "offline invoices on phone", "no signal on the job site", "phone app sync problem", "drafts disappeared on mobile"]),
]

_OPENERS = ["hi", "hello", "hey team", "urgent", "quick question", "help", "", "", "", "pls help", "good morning"]
_CONTEXT = ["", "", "i run a small design studio", "for my bakery", "since yesterday", "this is the third time",
            "on the iphone app", "on desktop", "my accountant asked", "really frustrated", "thanks in advance", "asap"]


def typo(text: str, rng: random.Random) -> str:
    words = text.split()
    if words and rng.random() < 0.35:
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 3:
            j = rng.randrange(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def make_tickets(per_article: int = 40, seed: int = 0, novel: bool = False):
    """Tickets per article. ``novel=False`` uses all but the last phrasing of
    each article; ``novel=True`` uses ONLY the last one (never seen in training)."""
    rng = random.Random(seed)
    tickets, pairs = {}, []
    for aid, _, _, _, all_phrasings in ARTICLES:
        phrasings = all_phrasings[-1:] if novel else all_phrasings[:-1]
        for n in range(per_article):
            core = rng.choice(phrasings)
            if not novel and rng.random() < 0.3:  # some people describe it twice
                core += " " + rng.choice(phrasings)
            text = " ".join(p for p in (rng.choice(_OPENERS), typo(core, rng), rng.choice(_CONTEXT)) if p)
            tid = f"{'N' if novel else 'T'}{aid}-{n:03d}"
            tickets[tid] = text
            pairs.append((tid, aid))
    return tickets, pairs


def main() -> None:
    articles = {a: {"title": t, "category": c, "body": b} for a, c, t, b, _ in ARTICLES}
    tickets, pairs = make_tickets()
    rng = random.Random(1)
    rng.shuffle(pairs)
    cut = int(len(pairs) * 0.8)
    train, test = pairs[:cut], pairs[cut:]
    val = train[: len(train) // 10]
    train = train[len(train) // 10 :]
    print(f"{len(articles)} articles, {len(tickets)} tickets: {len(train)} train / {len(val)} val / {len(test)} test")

    rec = Recommender(RecommenderConfig(epochs=40, batch_size=64, lr=3e-3, patience=6, eval_k=K), device="cpu")
    rec.fit(tickets, articles, train, val, verbose=False)

    item_ids = rec._item_ids

    def scorers_for(qs):
        tf = TfidfScorer(articles, item_ids, qs)
        tt = lambda qids: (rec._encode([qs[q] for q in qids], "query") @ rec._item_emb.T).numpy()  # noqa: E731

        def z(a):  # per-query standardisation so the two scores are comparable
            return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-9)

        return {
            "random": random_scorer(len(item_ids)),
            "most-used article": popularity_scorer(train, item_ids),
            "tf-idf keywords": tf,
            "two-tower": tt,
            "hybrid (tf-idf + two-tower)": lambda qids: z(tf(qids)) + z(tt(qids)),
        }

    test_q = {t: tickets[t] for t, _ in test}
    rows = compare(scorers_for(test_q), {t: {a} for t, a in test}, item_ids, K)
    print(f"\n(a) {len(test)} held-out tickets using familiar phrasings: right article in the top {K}?")
    print(format_table(rows))

    novel_tickets, novel_pairs = make_tickets(per_article=8, seed=2, novel=True)
    rows_novel = compare(scorers_for(novel_tickets), {t: {a} for t, a in novel_pairs}, item_ids, K)
    print(f"\n(b) {len(novel_pairs)} tickets using a phrasing NEVER seen in training (the honest test):")
    print(format_table(rows_novel))

    for q in ["got charged twice this month!!", "my client still hasnt paid me", "lost my phone and cant get the code",
              "need to bill a customer in euros", "how do i give my accountant access"]:
        top = rec.recommend(q, k=2)
        print(f"\n{q!r}\n" + "\n".join(f"  {m.score:.3f}  {m.record['title']}" for m in top))

    examples = {f"e{n}": t for n, t in enumerate(["got charged twice this month!!", "my client still hasnt paid me",
                                                 "lost my phone and cant get the code", "need a receipt with our vat number"])}
    meta = {"domain": "helpdesk", "k": K, "n_items": len(item_ids), "n_test_queries": len(novel_pairs),
            "dataset": "synthetic help center", "eval": "unseen phrasings",
            "baselines": {n: {c: round(v, 4) for c, v in m.items()} for n, m in rows_novel.items()}}
    rec.save(HERE / "model")
    out = rec.export_web(ROOT / "web" / "helpdesk.json", examples=examples, meta=meta, query_builder={"type": "text"})
    print(f"\nexported {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
