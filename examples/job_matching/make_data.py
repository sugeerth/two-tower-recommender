"""Generate a realistic-looking job-board dataset (fictional, seeded, offline).

Writes three files next to this script:

* ``jobs.csv``         -- id, title, company, location, seniority, skills, description
* ``candidates.csv``   -- id, headline, seniority, years, location, open_to_remote, skills, summary
* ``applications.csv`` -- query_id (candidate), item_id (job): who applied/was shortlisted

Why it's a good test bed: applications come from a *hidden* preference model
(role fit, skill overlap, seniority fit, location/remote preference, noise),
and candidates often write skills with aliases ("k8s", "golang", "ML", "JS")
while jobs use canonical names. Plain keyword matching misses those; a trained
two-tower model learns them from the interaction data.

Usage::

    python examples/job_matching/make_data.py            # default sizes
    python examples/job_matching/make_data.py --candidates 5000 --jobs 2000
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

ROLES = {
    "backend": {
        "titles": ["Backend Engineer", "Software Engineer, Backend", "API Engineer", "Platform Engineer"],
        "skills": ["python", "go", "java", "postgres", "redis", "grpc", "kafka", "microservices", "sql", "docker"],
    },
    "frontend": {
        "titles": ["Frontend Engineer", "Software Engineer, Web", "UI Engineer", "React Developer"],
        "skills": ["react", "typescript", "javascript", "css", "html", "nextjs", "graphql", "accessibility", "webpack"],
    },
    "fullstack": {
        "titles": ["Full-Stack Engineer", "Product Engineer", "Software Engineer, Full Stack"],
        "skills": ["react", "typescript", "nodejs", "postgres", "python", "graphql", "aws", "docker"],
    },
    "ml": {
        "titles": ["Machine Learning Engineer", "ML Engineer", "Applied Scientist", "AI Engineer"],
        "skills": ["python", "pytorch", "machine-learning", "deep-learning", "transformers", "llm", "mlops", "numpy", "kubernetes"],
    },
    "data_science": {
        "titles": ["Data Scientist", "Product Data Scientist", "Decision Scientist"],
        "skills": ["python", "sql", "statistics", "pandas", "experimentation", "machine-learning", "tableau", "r"],
    },
    "data_eng": {
        "titles": ["Data Engineer", "Analytics Engineer", "Data Platform Engineer"],
        "skills": ["sql", "spark", "airflow", "dbt", "snowflake", "kafka", "python", "aws"],
    },
    "devops": {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Infrastructure Engineer", "Cloud Engineer"],
        "skills": ["kubernetes", "terraform", "aws", "docker", "go", "linux", "prometheus", "ci-cd", "gcp"],
    },
    "mobile": {
        "titles": ["iOS Engineer", "Android Engineer", "Mobile Engineer", "React Native Developer"],
        "skills": ["swift", "kotlin", "ios", "android", "react-native", "typescript", "graphql"],
    },
    "security": {
        "titles": ["Security Engineer", "Application Security Engineer", "Cloud Security Engineer"],
        "skills": ["security", "penetration-testing", "aws", "python", "linux", "iam", "threat-modeling"],
    },
}

# Roles that are "close" (people cross over between them).
NEIGHBORS = {
    ("backend", "fullstack"), ("frontend", "fullstack"), ("backend", "devops"),
    ("ml", "data_science"), ("data_eng", "data_science"), ("ml", "data_eng"),
    ("frontend", "mobile"), ("devops", "security"), ("backend", "data_eng"),
}

# How candidates sometimes write skills (jobs always use the canonical name).
ALIASES = {
    "kubernetes": ["k8s"], "go": ["golang"], "javascript": ["js", "es6"], "typescript": ["ts"],
    "machine-learning": ["ml"], "deep-learning": ["dl", "neural-nets"], "postgres": ["postgresql", "psql"],
    "aws": ["amazon-web-services"], "gcp": ["google-cloud"], "nodejs": ["node", "node.js"],
    "react": ["reactjs", "react.js"], "nextjs": ["next.js"], "ci-cd": ["cicd", "github-actions"],
    "llm": ["llms", "genai"], "terraform": ["iac"], "statistics": ["stats"], "react-native": ["rn"],
    "experimentation": ["a/b-testing", "ab-testing"], "transformers": ["huggingface"],
    "penetration-testing": ["pentesting"], "pytorch": ["torch"], "security": ["infosec", "appsec"],
}

SENIORITY = ["junior", "mid", "senior", "staff"]
YEARS = {"junior": (0, 2), "mid": (2, 5), "senior": (5, 10), "staff": (9, 18)}
LOCATIONS = ["San Francisco", "New York", "Seattle", "Austin", "London", "Berlin", "Toronto", "Bangalore"]

_CO_A = ["Blue", "North", "Bright", "Quiet", "Iron", "Silver", "Cloud", "Paper", "Atlas", "Nimbus", "Orbit", "Maple"]
_CO_B = ["Harbor", "Labs", "Works", "Systems", "Analytics", "Health", "Pay", "Logic", "Grid", "Robotics", "Foods", "Freight"]

JOB_BLURBS = [
    "You will design and ship {a} services used by millions, working closely with product.",
    "Join a small team building {a} infrastructure from scratch. Strong ownership expected.",
    "We are scaling our {a} platform and need someone who cares about reliability and clean code.",
    "Help us modernize a legacy {a} stack; you will mentor others and set technical direction.",
]
CAND_BLURBS = [
    "{y} years building {a} systems. Enjoy mentoring and shipping fast.",
    "Engineer with {y} yrs experience, mostly {a}. Looking for a team with strong engineering culture.",
    "{y}+ years in {a}; recently focused on performance and developer experience.",
    "Self-taught engineer, {y} years of {a} work across startups.",
]


def _alias(skill: str, rng: random.Random, p: float) -> str:
    if skill in ALIASES and rng.random() < p:
        return rng.choice(ALIASES[skill])
    return skill


def _role_fit(a: str, b: str) -> float:
    if a == b:
        return 1.0
    return 0.45 if (a, b) in NEIGHBORS or (b, a) in NEIGHBORS else 0.0


def make(n_candidates: int, n_jobs: int, seed: int, out: Path) -> None:
    rng = random.Random(seed)
    roles = list(ROLES)

    jobs = []
    for j in range(n_jobs):
        role = rng.choice(roles)
        sen = rng.choices(SENIORITY, weights=[2, 4, 4, 1.5])[0]
        pool = ROLES[role]["skills"]
        skills = rng.sample(pool, rng.randint(3, min(6, len(pool))))
        loc = "Remote" if rng.random() < 0.3 else rng.choice(LOCATIONS)
        title = rng.choice(ROLES[role]["titles"])
        jobs.append({
            "id": f"J{j:04d}",
            "title": f"{sen.capitalize()} {title}" if sen != "mid" else title,
            "company": f"{rng.choice(_CO_A)}{rng.choice(_CO_B)}",
            "location": loc,
            "seniority": sen,
            "skills": skills,
            "description": rng.choice(JOB_BLURBS).format(a=role.replace("_", " ")),
            "_role": role,
            "_pop": rng.lognormvariate(0, 0.5),  # some companies are just more attractive
        })

    cands = []
    for c in range(n_candidates):
        role = rng.choice(roles)
        sen = rng.choices(SENIORITY, weights=[3, 4, 3, 1])[0]
        pool = ROLES[role]["skills"]
        core = rng.sample(pool, rng.randint(3, min(6, len(pool))))
        if rng.random() < 0.35:  # some cross-over skills
            core.append(rng.choice(ROLES[rng.choice(roles)]["skills"]))
        core = list(dict.fromkeys(core))
        alias_p = rng.uniform(0.2, 0.8)  # how much this person uses slang
        years = rng.randint(*YEARS[sen])
        head_title = rng.choice(ROLES[role]["titles"])
        cands.append({
            "id": f"C{c:04d}",
            "headline": head_title if rng.random() < 0.7 else f"{head_title} | {_alias(core[0], rng, 0.5)}",
            "seniority": sen,
            "years": years,
            "location": rng.choice(LOCATIONS),
            "open_to_remote": rng.choice(["yes", "yes", "no"]),
            "skills": [_alias(s, rng, alias_p) for s in core],
            "summary": rng.choice(CAND_BLURBS).format(y=years, a=_alias(core[0], rng, alias_p)),
            "_role": role,
            "_skills": set(core),
        })

    # Hidden preference model -> who applied / got shortlisted where.
    apps = []
    for c in cands:
        utils = []
        for j in jobs:
            js = set(j["skills"])
            overlap = len(c["_skills"] & js) / len(c["_skills"] | js)
            sen_gap = abs(SENIORITY.index(c["seniority"]) - SENIORITY.index(j["seniority"]))
            if j["location"] == "Remote":
                loc = 0.6 if c["open_to_remote"] == "yes" else -0.3
            else:
                loc = 0.8 if j["location"] == c["location"] else -1.2
            u = 3.0 * _role_fit(c["_role"], j["_role"]) + 4.0 * overlap - 0.9 * sen_gap + loc + 0.4 * math.log(j["_pop"])
            u += -math.log(-math.log(rng.random() + 1e-12) + 1e-12) * 0.6  # Gumbel noise
            utils.append((u, j["id"]))
        utils.sort(reverse=True)
        for _, jid in utils[: rng.randint(2, 5)]:
            apps.append({"query_id": c["id"], "item_id": jid})

    out.mkdir(parents=True, exist_ok=True)
    _write(out / "jobs.csv", jobs, ["id", "title", "company", "location", "seniority", "skills", "description"])
    _write(out / "candidates.csv", cands,
           ["id", "headline", "seniority", "years", "location", "open_to_remote", "skills", "summary"])
    _write(out / "applications.csv", apps, ["query_id", "item_id"])
    print(f"wrote {len(jobs)} jobs, {len(cands)} candidates, {len(apps)} applications to {out}")


def _write(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([";".join(r[c]) if isinstance(r[c], list) else r[c] for c in cols])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=HERE / "data")
    a = ap.parse_args()
    make(a.candidates, a.jobs, a.seed, a.out)
