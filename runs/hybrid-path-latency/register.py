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
    metric = ("실제 텍스트 − 기본 그래프 희소 회수율 차이 (%p), 고정 탐색 폭 160" if phase=="path"
              else "실제 텍스트 − 기본 그래프 희소 회수율 차이 (%p), 동일 시간 보간")
    for s in (42,43,44):
        rid = f"bkms-20261208-{phase}-{s}"
        names.append(rid)
        spec = dict(run_id=rid,hypothesis="상품에 맞는 텍스트로 HNSW를 구축하면 같은 탐색 조건에서 희소상품 회수율이 높아진다.",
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
                     metricdir/"latency_recovery.pdf", Path("실험/hybrid_latency_plot.py")]
            evidence["curve_provenance"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        put(artifact,evidence)
        call("runs","finish",rid,"--value",str(value),"--artifact",str(artifact))
        state=json.loads(call("runs","status",rid))
        assert state["state"]=="finished" and state["value"]==value
    if mode!="plan":
        manifest=metricdir/(phase+"_figure.json")
        put(manifest,dict(figure_id="bkms-20261208-"+phase,title="상품 텍스트 그래프의 희소상품 회수율 증가",
                          metric=metric,aggregation="mean_across_seeds",selection="세 시드 42, 43, 44, 네 카테고리 모두 포함",
                          exclusion="제외 없음",groups={"텍스트와 기본의 차이":names},value_key="value"))
        print(call("figure",str(manifest)))
