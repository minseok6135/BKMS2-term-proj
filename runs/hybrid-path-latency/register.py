"""Backfill the existing Slurm runs in the newly enabled project ledger."""
import csv, hashlib, json, statistics, subprocess, sys
from pathlib import Path

harness = "/home/s2/jihwanyu/.local/share/research-harness/entry.py"
out = Path("runs/hybrid-path-latency/ledger")
out.mkdir(parents=True,exist_ok=True)
metricdir = Path("data/hybrid_path_latency")
rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
cats = ["Health_and_Household","Toys_and_Games","Patio_Lawn_and_Garden","Arts_Crafts_and_Sewing"]
def call(*argv):
    return subprocess.check_output([sys.executable,harness,*argv],text=True)
def put(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
mode = sys.argv[1]
for phase,job in (("path","957017"),("latency","957031")):
    if mode not in ("plan",phase):
        continue
    names=[]
    metric = ("Product text minus baseline rare-item recovery (pp), fixed search width 160" if phase=="path"
              else "Product text minus baseline rare-item recovery (pp), interpolated at equal search time")
    for s in (42,43,44):
        rid = f"bkms-20261208-{phase}-{s}"
        names.append(rid)
        spec = dict(run_id=rid,hypothesis="HNSW construction using the corresponding product text improves rare-item recovery under the same search conditions.",
                    baseline="Same builder BPR only, hybrid query, shared Exact top 10",
                    change="Enable genuine rare-edge item TF-IDF in construction; see 3 trace / 4 timing arms",
                    dataset="Amazon Reviews 2023, Health/Toys/Patio/Arts, fixed-reference-20261207",
                    split="all-history, 2000 validation and 8000 test per category",seed=s,metric=metric,
                    success="text exceeds base; inspect paired category results, shuffle routes and actual test latency",
                    command=(["srun","-n1","bash","runs/hybrid-path-latency/case.sh","hybrid_path_trace"] if phase=="path"
                             else ["sbatch","runs/hybrid-path-latency/time-suite.sh"]),
                    code_revision=rev+" + runs/hybrid-path-latency/ledger/source.tar.gz",
                    note="Retrospective registration requested after original dispatch; all categories and comparison arms shared one job series.",
                    slurm_job=job)
        path=out/(rid+".json")
        if mode=="plan":
            put(path,spec)
            call("runs","plan",str(path))
            call("runs","start",rid,"--cluster","gsds","--job-id",job)
            continue
        source=metricdir/("paths_by_seed.csv" if phase=="path" else "equal_time_interpolation.csv")
        with source.open() as f:
            rows=[r for r in csv.DictReader(f) if int(r["seed"])==s]
        deltas=[]
        for cat in cats:
            lookup={r["arm"]:r for r in rows if r["category"]==cat}
            def ratio(arm):
                r=lookup[arm]
                return 100*int(r["returned"])/int(r["slots"]) if phase=="path" else float(r["rare_pct"])
            deltas.append(ratio("text")-ratio("base"))
        value=statistics.mean(deltas)
        artifact=out/(rid+"-metric.json")
        evidence = dict(value=value,category_deltas_pp=dict(zip(cats,deltas)),source=str(source),job=job,seed=s)
        if phase=="latency":
            files = [source, metricdir/"selected_test.csv", metricdir/"test_curves.csv",
                     metricdir/"latency_recovery.pdf", Path("experiments/hybrid_latency_plot.py")]
            evidence["curve_provenance"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        put(artifact,evidence)
        call("runs","finish",rid,"--value",str(value),"--artifact",str(artifact))
        state=json.loads(call("runs","status",rid))
        assert state["state"]=="finished" and state["value"]==value
    if mode!="plan":
        manifest=metricdir/(phase+"_figure.json")
        put(manifest,dict(figure_id="bkms-20261208-"+phase,title="Rare-item recovery gain from product text in HNSW construction",
                          metric=metric,aggregation="mean_across_seeds",selection="All four categories and seeds 42, 43, 44",
                          exclusion="None",groups={"Text minus baseline":names},value_key="value"))
        print(call("figure",str(manifest)))
