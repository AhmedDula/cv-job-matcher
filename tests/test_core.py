import sys
sys.path.insert(0, "src")
import random
from cvmatch.metrics import precision_at_k, ndcg_at_k
from cvmatch.skills import extract_skills
from cvmatch.data_gen import make_cvs, make_jobs
from cvmatch.features import FEATURES, fit_tfidf, pair_features, skill_set


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k([3, 2, 1, 0], 4) == 1.0
    assert ndcg_at_k([0, 1, 2, 3], 4) < 1.0


def test_ndcg_with_no_slots():
    # k=0 means no ranked slots to judge: score 0, same as precision_at_k.
    assert ndcg_at_k([3, 2, 1], 0) == 0.0
    assert ndcg_at_k([], 5) == 0.0


def test_precision():
    assert precision_at_k([3, 0, 2, 1], 4) == 0.5


def test_precision_with_no_slots():
    # k=0 means no ranked slots to judge: score 0 instead of dividing by zero.
    assert precision_at_k([3, 2, 1], 0) == 0.0
    assert precision_at_k([], 5) == 0.0


def test_extract_skills():
    s = extract_skills("Built REST API in Python with Node.js and CSS")
    assert {"python", "node.js", "css", "rest api"} <= s
    assert "java" not in s and "script" not in s


def test_data_shapes():
    rng = random.Random(0)
    assert len(make_cvs(10, rng)) == 10 and len(make_jobs(8, rng)) == 8


def test_job_with_no_required_skills():
    # A custom job with no detected skills has required="" — that is zero
    # required skills, not one missing skill named "".
    assert skill_set("") == set() and skill_set("Python; docker ;") == {"python", "docker"}
    tfidf = fit_tfidf(["python developer with docker", "looking for a teammate"])
    cv = {"text": "python developer with docker", "skills": "python;docker",
          "years": 3, "education": "Bachelor"}
    job = {"text": "looking for a teammate", "required": "", "preferred": "", "min_years": 2}
    feats = dict(zip(FEATURES, pair_features(tfidf, cv, job)))
    assert feats["req_coverage"] == 0.0 and feats["n_req_missing"] == 0
