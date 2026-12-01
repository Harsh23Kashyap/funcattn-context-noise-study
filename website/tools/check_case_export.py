"""Check a case-bench export against the run of record. Exit 0 only if every value matches.

Usage: python3 website/tools/check_case_export.py <export.json> [--selftest]
--selftest also plants four corruptions in copies of the export and requires each one to be rejected.
"""
import copy
import gzip
import hashlib
import json
import math
import os
import sys

WEBSITE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG = os.path.dirname(WEBSITE)
PER_EPISODE = "results/extension/eval/per-episode.json.gz"
LEVELS = ["0", "0.01", "0.03", "0.1", "0.3"]
RAW_LEVELS = ["0.0", "0.01", "0.03", "0.1", "0.3"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_context():
    data_path = os.path.join(WEBSITE, "dist", "data.json")
    if not os.path.exists(data_path):
        data_path = os.path.join(WEBSITE, "public", "data.json")
    data = json.load(open(data_path))
    return {
        "data": data,
        "claims": {c["id"] for c in json.load(open(os.path.join(PKG, "claims.json")))["claims"]},
        "raw": json.load(gzip.open(os.path.join(PKG, PER_EPISODE))),
        "raw_sha256": sha256(os.path.join(PKG, PER_EPISODE)),
        "cohort": json.load(open(os.path.join(WEBSITE, "build", "cohort-extract.json"))),
    }


def check(rec, ctx):
    problems = []
    data = ctx["data"]
    body = {k: v for k, v in data.items() if k != "data_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["data_sha256"]:
        problems.append("the site's data.json does not match its own data_sha256")
    if rec.get("schema") != 1:
        problems.append("schema is not 1")
    if rec.get("package_version") != data["package_version"]:
        problems.append("package_version differs from the site")
    if rec.get("data_sha256") != data["data_sha256"]:
        problems.append("data_sha256 differs from the site's data.json")
    if not rec.get("claim_ids") or not set(rec["claim_ids"]) <= ctx["claims"]:
        problems.append("claim_ids missing or not in claims.json")
    case = rec.get("case", {})
    K, task = str(case.get("K")), case.get("task")
    if K not in ctx["raw"]["mse"] or not isinstance(task, int) or not 0 <= task < len(ctx["cohort"]["K"].get(K, {}).get("amplitude", [])):
        return problems + [f"K {K} or task {task} not in the run of record"]
    if case.get("source") != PER_EPISODE or case.get("source_sha256") != ctx["raw_sha256"]:
        problems.append("source or source_sha256 differs from the per-episode file")
    rec_cases = data["cases"].get(K, {})
    if case.get("cases_file") != rec_cases.get("file") or case.get("cases_sha256") != rec_cases.get("sha256"):
        problems.append("cases_file or cases_sha256 differs from the site's data.json")
    if not math.isclose(case.get("amplitude", math.nan), ctx["cohort"]["K"][K]["amplitude"][task], rel_tol=1e-12) or \
            not math.isclose(case.get("phase", math.nan), ctx["cohort"]["K"][K]["phase"][task], rel_tol=1e-12):
        problems.append("amplitude or phase differs from the regenerated cohort")
    methods = set(ctx["raw"]["mse"][K]["0.0"])
    mse = case.get("mse", {})
    if set(mse) != methods:
        problems.append("methods differ from the run of record")
    compared = 0
    for m in methods & set(mse):
        for lv, raw_lv in zip(LEVELS, RAW_LEVELS):
            got, want = mse[m].get(lv), ctx["raw"]["mse"][K][raw_lv][m][task]
            compared += 1
            if not isinstance(got, (int, float)) or not math.isclose(got, want, rel_tol=5.1e-4, abs_tol=1e-300):
                problems.append(f"{m} at noise {lv}: {got} against {want} in the per-episode file")
    cmp_ = rec.get("compare", {})
    a, b = cmp_.get("a"), cmp_.get("b")
    if a not in mse or b not in mse or a == b:
        problems.append("compare names two methods that are not both in the export")
    else:
        for lv in LEVELS:
            want = mse[b][lv] / mse[a][lv] if mse[a][lv] else math.inf
            got = cmp_.get("ratio_b_over_a", {}).get(lv)
            if got is None or not math.isclose(got, want, rel_tol=1e-9):
                problems.append(f"ratio at noise {lv} does not follow from the exported values")
    return problems, compared


def run(rec, ctx):
    out = check(rec, ctx)
    return out if isinstance(out, tuple) else (out, 0)


def selftest(rec, ctx):
    planted = []
    def plant(name, fn):
        bad = copy.deepcopy(rec)
        fn(bad)
        planted.append((name, bool(run(bad, ctx)[0])))
    m = next(iter(rec["case"]["mse"]))
    plant("one value moved by 1%", lambda r: r["case"]["mse"][m].__setitem__("0.1", r["case"]["mse"][m]["0.1"] * 1.01))
    plant("task index shifted by one", lambda r: r["case"].__setitem__("task", (r["case"]["task"] + 1) % 2000))
    plant("data_sha256 changed", lambda r: r.__setitem__("data_sha256", "0" * 64))
    plant("ratio edited", lambda r: r["compare"]["ratio_b_over_a"].__setitem__("0", r["compare"]["ratio_b_over_a"]["0"] * 2))
    return planted


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    rec = json.load(open(args[0]))
    ctx = load_context()
    problems, compared = run(rec, ctx)
    for p in problems:
        print("FAIL", p)
    if not problems:
        print(f"ok   {compared} of {compared} values match the per-episode file (K = {rec['case']['K']}, task {rec['case']['task']})")
    if "--selftest" in sys.argv and not problems:
        for name, rejected in selftest(rec, ctx):
            print(("ok  " if rejected else "FAIL") + f" planted corruption rejected: {name}")
            if not rejected:
                problems.append(f"planted corruption accepted: {name}")
    print("export check", "FAIL" if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
