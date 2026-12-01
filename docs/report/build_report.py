"""Build the report with LaTeX and render figures from measured artifacts."""
import argparse
import csv
import json
import statistics
import subprocess
import tempfile
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ONE_IMAGE = ROOT / "benchmarks" / "one_image"
CORE = ("fa2", "sparse-fa4", "pisa-fa4", "vc")
LABEL = {
    "fa2": "Dense FA2", "sparse-fa4": "Sparse (FA4)", "pisa-fa4": "PiSA (FA4)",
    "vc": "VC prototype", "fp32": "FP32 control", "dense-fa4": "Dense FA4",
    "pisa-single": "CUDA PiSA", "sagebwd-study": "SageBwd reconstruction",
}
COLORS = {"vc": "#19786e", "fa2": "#203e5a", "pisa-fa4": "#d48751", "sparse-fa4": "#847298"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def read(path):
    return json.loads(path.read_text())


def emit(work, name, value):
    (work / (name + ".tex")).write_text(value + "\n")


def table(headers, rows):
    cols = "l" + "r" * (len(headers) - 1)
    line = lambda cells: " & ".join(map(str, cells)) + r"\\"
    return "\n".join([r"\begin{center}\small\begin{tabular}{" + cols + "}", r"\toprule",
                      line(headers), r"\midrule", *map(line, rows), r"\bottomrule\end{tabular}\end{center}"])


def pilot(work):
    values = np.array([7., 8., 10., 9., -4., -6., -3., -5., 1., 2., 0., 1.])
    means = values.reshape(3, 4).mean(axis=1).repeat(4)
    colors = np.repeat(["#19786e", "#203e5a", "#d48751"], 4)
    fig, axes = plt.subplots(1,2,figsize=(7.0,1.65),sharey=True,layout="constrained")
    for ax, series, title in zip(axes,[values, values-means],["Grouped values","Within-tile residuals"]):
        ax.bar(np.arange(12), series, color=colors,width=.78)
        ax.axhline(0,color="#505b60",linewidth=.75)
        ax.set_xticks([1.5,5.5,9.5],labels=["Tile 1","Tile 2","Tile 3"])
        ax.set_yticks([-5,0,5,10])
        ax.set_title(title,loc="left",fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Channel value",fontsize=9)
    for tile in range(3):
        axes[0].hlines(means[tile*4],tile*4-.45,tile*4+3.45,color="black",linewidth=1.5)
    fig.savefig(work/"value-tiles.pdf")
    plt.close(fig)
    data = ONE_IMAGE / "b200-matched"
    fa4, pisa = [read(data / ("measured-" + m) / "results.json") for m in ("fa4", "pisa")]
    for key in ("hardware", "torch", "seed", "steps", "optimizer", "train_pixels", "held_out_pixels", "head_width"):
        assert fa4[key] == pisa[key]
    rows = [[name, f"{r['final']['train']['psnr_db']:.2f}", f"{r['final']['held_out']['psnr_db']:.2f}",
             f"{r['mean_step_wall_ms']:.2f}"] for name,r in [("Dense FA4",fa4),("CUDA PiSA",pisa)]]
    emit(work, "pilotnumbers", table(["Method","Train PSNR (dB)","Held-out PSNR (dB)","ms/step"], rows))
    fig, axes = plt.subplots(1,3,figsize=(6.5,1.65),layout="constrained")
    for ax,title,path in zip(axes,["Target","Dense FA4","CUDA PiSA"],
                             [ONE_IMAGE/"target.png",data/"measured-fa4/reconstruction.png",data/"measured-pisa/reconstruction.png"]):
        with Image.open(path) as image:
            ax.imshow(image.convert("L"), cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        ax.set_title(title,fontsize=10)
        ax.axis("off")
    fig.savefig(work/"pilot.pdf")
    plt.close(fig)
    rows = []
    for path in sorted((ONE_IMAGE / "scaling-runs").glob("*/measurements.json")):
        packet = read(path)
        assert packet["hardware"] == "NVIDIA B200" and packet["single_host"]
        for row in packet["rows"]:
            host = path.parent.name.split("-")[0]
            speed = row.get("speedup")
            rows.append([host, "Dense FA4" if row["backend"] == "fa4" else "CUDA PiSA",
                         row["gpu_count"], f"{row['milliseconds_per_step']:.2f}",
                         f"{speed:.2f}$\\times$" if speed is not None else "---"])
    rows.sort(key=lambda r: ({"one":1,"two":2,"four":4,"eight":8}.get(r[0],99), r[2],r[1]))
    emit(work,"scaling", table(["B200s on host","Method","Ranks","ms/step","Speedup"],rows))
    source = (ROOT/"docs/backends.md").read_text().split("Wall, microseconds:",1)[1]
    rows = []
    for line in source.splitlines():
        cells=[s.strip() for s in line.strip("|").split("|")]
        if len(cells)==11 and cells[0]=="1" and cells[1] in ("4096","8192") and cells[2:4]==["8","0.25"]:
            rows.append([cells[1], cells[4], cells[6], cells[10]])
    assert len(rows)==2
    emit(work,"b300",table(["Tokens","Dense FA4","Sparse FA4","CUDA PiSA"],rows))


def load_sweeps(folders):
    records = {}
    for folder in folders:
        assert folder.is_dir(), folder
        for p in folder.rglob("*.json"):
            if not p.name.startswith(("numerics_","timing_","toy_")):
                continue
            row = read(p)
            if row["hardware"] != "NVIDIA B200":
                continue
            key = (row["mode"], row["method"], p.name)
            if key in records and records[key] != row:
                raise ValueError(f"Multiple measurements for {p.name}: select the audited runs explicitly")
            records[key] = row
    return list(records.values())


def kernel_checks(work):
    controls=read(ROOT/"benchmarks/results/proposal-baselines/b200-preflight.json")
    sage=read(ROOT/"benchmarks/results/sagebwd/b200-oracle-check.json")
    assert "B200" in controls["gpu"] and "B200" in sage["device"]
    rows=[]
    unequal=[]
    for method in CORE[:3]:
        cases=[c for c in controls["cases"] if c["method"]==method]
        observed=[(c["length"],tensor,values) for c in cases for tensor,values in c["measurements"].items()]
        assert cases and all(c["measurements"].keys()=={"out","dq","dk","dv"} for c in cases)
        unequal.extend((method,s,t) for s,t,v in observed if not v["repeat_bitwise_equal"])
        rows.append([LABEL[method],len(cases),f"{100*max(v['implementation']['rrmse'] for _,_,v in observed):.3f}",
                     f"{100*max(v['bf16_control']['rrmse'] for _,_,v in observed):.3f}",
                     f"{min(v['implementation']['cosine'] for _,_,v in observed):.5f}",
                     f"{sum(v['repeat_bitwise_equal'] for _,_,v in observed)}/{len(observed)}"])
    emit(work,"baselinechecks",table(["Backend","Cases",r"Err. (\%)",r"Floor (\%)","Min. cosine","Equal"],rows))
    assert all(m=="fa2" and t=="dq" for m,_,t in unequal)
    emit(work,"unequal","The default FA2 query gradient differed bitwise upon repeat at sequence lengths "+
         ", ".join(str(s) for _,s,_ in unequal)+". Other tensors in this test repeated exactly." if unequal
         else "Every tensor in this test repeated exactly.")
    rows=[]
    for dtype in ("torch.bfloat16","torch.float16"):
        cases=[r for r in sage["cases"] if r["storage_dtype"]==dtype]
        assert len(cases)==4
        relative=[v["relative_l2"] for c in cases for v in c["kernel_vs_reference"].values()]
        dense=[v["relative_l2"] for c in cases for v in c["quantization_vs_dense_fp64"].values()]
        rows.append([dtype.split(".")[-1],len(cases),f"{100*max(relative):.3f}",f"{100*max(dense):.2f}",
                     f"{sum(c['bitwise_repeat'] for c in cases)}/{len(cases)}"])
    emit(work,"sagechecks",table(["Storage dtype","Cases",r"Kernel/oracle err. (\%)",r"Dense err. (\%)","Equal cases"],rows))


def numerical_table(records):
    rows = [r for r in records if r["mode"]=="numerics" and r["method"]=="vc"]
    if not rows:
        return []
    data = []
    for row in sorted(rows,key=lambda r:(r.get("input_source",{}).get("case",""),r["shape_bshd"][1])):
        source = row["input_source"]
        case = (source.get("case") or source.get("type") or source.get("kind") or "captured") if isinstance(source,dict) else str(source)
        cmp = row["comparisons"]
        assert {k for k in cmp} == {"out","dq","dk","dv"}
        entry = [case.replace("_",r"\_"), row["shape_bshd"][1]]
        for name in ("out","dq","dk","dv"):
            entry.append(f"{100*cmp[name]['kernel_vs_surrogate_fp64']['rrmse']:.3f}")
        data.append(entry)
    overview = []
    for method in (*CORE,"dense-fa4","pisa-single","sagebwd-study"):
        batches = [r for r in records if r["mode"]=="numerics" and r["method"]==method]
        if not batches: continue
        cmps = [c for r in batches for c in r["comparisons"].values()]
        impl = max(c["kernel_vs_surrogate_fp64"]["rrmse"] for c in cmps)
        bf = max(c["plain_bf16_vs_surrogate_fp64"]["rrmse"] for c in cmps)
        dense = max(c["kernel_vs_dense_fp64"]["rrmse"] for c in cmps)
        cosine = min(c["kernel_vs_dense_fp64"]["cosine"] for c in cmps)
        equal = sum(c["two_automatic_runs_bitwise_equal"] for c in cmps)
        overview.append([LABEL[method],f"{impl*100:.3f}",f"{bf*100:.3f}",f"{dense*100:.3f}",
                         f"{cosine:.4f}",f"{equal}/{len(cmps)}"])
    return [r"\subname{VC kernel agreement}", table(["Case","Tokens","Output","$dQ$","$dK$","$dV$"],data),
            r"\figcap{Relative RMS error in percent versus the FP64 implementation of the same surrogate.}",
            r"\subname{Rounding and approximation across methods}",
            table(["Method",r"Rule err.\%",r"BF16 floor\%",r"Dense err.\%","Cosine","Equal"],overview),
            r"\figcap{Each error column is the maximum relative RMS error in percent across the measured cases and four tensors. Cosine is the minimum against dense FP64. Equal counts bitwise-identical repeated tensors. Maxima in different columns can occur on different tensors.}"]


def timing_plot(work, records):
    rows = [r for r in records if r["mode"]=="timing" and r["method"] in CORE and r["keep_fraction"] in (1,.25)]
    if not rows:
        return []
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.8),layout="constrained")
    for m in CORE:
        measured = sorted((r for r in rows if r["method"]==m),key=lambda r:r["shape_bshd"][1])
        if not measured: continue
        x = [r["shape_bshd"][1] for r in measured]
        for ax,phase in zip(axes,("backward","combined")):
            y = [r["timing"][phase]["median_us"]/1000 for r in measured]
            ax.plot(x,y,"o-",label=LABEL[m],color=COLORS[m],ms=4)
    for ax,title in zip(axes,("Backward","Forward + backward")):
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.set_xlabel("Sequence length (tokens)")
        ax.set_ylabel("Median time (ms)")
        ax.set_yscale("log")
        ax.grid(axis="y",alpha=.22)
    axes[0].legend(fontsize=7.5,frameon=False)
    fig.savefig(work/"timing.pdf")
    plt.close(fig)
    base_rows = [r for r in rows if r["shape_bshd"][1]==max(e["shape_bshd"][1] for e in rows)]
    metrics = []
    for r in sorted(base_rows,key=lambda x:CORE.index(x["method"])):
        phases=r["timing"]
        metrics.append([LABEL[r["method"]],r["shape_bshd"][1],
                        *[f"{phases[p]['median_us']/1000:.3f}" for p in ("forward","backward","combined")],
                        f"{phases['combined']['pytorch_peak_allocated_bytes']/2**20:.1f}"])
    return [r"\newpage\secname{Kernel time and memory}",r"\includegraphics[width=\linewidth]{timing.pdf}",
            r"\figcap{B200 latency on a log scale. Sparse arms use a 25\% keep fraction where measured. Combined calls include grouping and preprocessing.}",
            table(["Method","Tokens","Fwd (ms)","Bwd (ms)","Both (ms)","Peak (MiB)"],metrics),
            r"\figcap{Largest plotted sequence length. Peak is total PyTorch allocator memory during the combined call.}"]


def toy_table(work, records):
    rows = [r for r in records if r["mode"]=="toy"]
    if not rows:
        return []
    tasks = ("line","quadratic","curve","trig")
    summary = []
    for method in (*CORE,"fp32","dense-fa4","pisa-single","sagebwd-study"):
        chosen = {r["task"]:r for r in rows if r["method"]==method}
        if chosen:
            summary.append([LABEL[method],*[f"{statistics.mean(batch['r2'] for batch in chosen[t]['held_out']):.4f}" if t in chosen else "---" for t in tasks],
                            f"{statistics.mean(r['full_step_ms_mean'] for r in chosen.values()):.2f}"])
    fig, axes=plt.subplots(2,2,figsize=(7.0,4.45),layout="constrained",sharex=True,sharey=False)
    for ax,task in zip(axes.flat,tasks):
        for method in ("fp32", *CORE):
            row = next((e for e in rows if e["task"]==task and e["method"]==method),None)
            if row is None: continue
            losses=np.array(row["losses"])
            width=min(10,len(losses))
            curve=np.convolve(losses,np.ones(width)/width,"valid")
            ax.plot(np.arange(width,len(losses)+1),curve,label=LABEL[method],
                    color=COLORS.get(method,"#888888"),lw=1.3)
        ax.set_title(task.title(),loc="left",fontsize=10,fontweight="bold")
        ax.set_yscale("log")
        ax.grid(axis="y",alpha=.22)
    for ax in axes[-1,:]: ax.set_xlabel("Optimizer step")
    for ax in axes[:,0]: ax.set_ylabel("Training MSE")
    axes[0,0].legend(loc="best",fontsize=7.5,frameon=False)
    fig.savefig(work/"toys.pdf")
    plt.close(fig)
    return [r"\newpage\secname{Four regression problems}",table(["Method","Line","Quadratic","Curve","Trig","ms/step"],summary),
            r"\figcap{Held-out $R^2$ by task. The final column averages full-step latency across the measured tasks.}",
            r"\includegraphics[width=\linewidth]{toys.pdf}",
            r"\figcap{Rolling mean training loss over ten steps. Each step receives a fresh draw of inputs.}"]


def qwen_panels(work, folder):
    expected = ("loss-curves.png","fixed-seed-samples.png","summary.csv")
    assert all((folder / f).is_file() for f in expected)
    with (folder/"summary.csv").open() as stream: rows=list(csv.DictReader(stream))
    assert len(rows)==4 and len({r["method"] for r in rows})==4
    for name in expected[:2]:
        (work/name).write_bytes((folder/name).read_bytes())
    vals = [[r["method"],f"{float(r['mean_final_20_loss']):.5f}",f"{float(r['final_image_psnr_db']):.2f}",
             f"{float(r['training_seconds'])/60:.1f}"] for r in rows]
    return [r"\newpage\secname{Single-prompt Qwen-Image results}",table(["Method","Final 20-step loss","PSNR (dB)","Training (min)"],vals),
            r"\includegraphics[width=\linewidth]{loss-curves.png}",
            r"\figcap{Identical scheduled noise across arms. Faint traces show individual steps and solid curves show the rolling mean.}",
            r"\newpage\secname{Fixed-seed Qwen-Image samples}",
            r"\begin{center}\includegraphics[width=\linewidth,height=.74\textheight,keepaspectratio]{fixed-seed-samples.png}\end{center}",
            r"\figcap{Each row uses the corresponding attention method throughout the pretrained model. Columns compare fixed checkpoints against the target with a shared sampling seed.}"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",action="append",type=Path,default=[],help="Audited study output directory; repeat for separate runs")
    p.add_argument("--qwen-summary",type=Path,help="Output from benchmarks/qwen_image/summarize.py")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    records=load_sweeps(args.data)
    dest=args.output.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        work=Path(t)
        (work/"report.tex").write_bytes((HERE/"report.tex").read_bytes())
        shutil.copyfile(ROOT/"benchmarks/qwen_study_inputs/target.png",work/"qwen-target.png")
        pilot(work)
        kernel_checks(work)
        emit(work,"stage",r"\newcommand{\reportstage}{WORKING VERSION}")
        emit(work,"abstractresults","The secondary study measures single-pass PiSA against dense FA4 on one B200. The proposal's primary endpoint is four-way Qwen-Image memorization.")
        parts=numerical_table(records)
        if parts: parts=[r"\newpage\secname{Numerical results}",*parts]
        parts+=timing_plot(work,records)+toy_table(work,records)
        if args.qwen_summary: parts+=qwen_panels(work,args.qwen_summary)
        emit(work,"studyresults","\n".join(parts))
        emit(work,"conclusion","The high-precision implementation and directional tests establish the local surrogate's behavior on the tested inputs. The coordinate pilot establishes that PiSA and FA4 can train a small regressor. The final interpretation requires the measured proposal sweep and a visual review of the four matched Qwen-Image runs.")
        subprocess.run(["pdflatex","-halt-on-error","-interaction=batchmode","report.tex"],cwd=work,check=True)
        dest.write_bytes((work/"report.pdf").read_bytes())


if __name__ == "__main__":
    main()
