# =====================================================================
# Analyse comparative des 4 pipelines : chargement des résultats JSON,
# tableaux de synthèse et graphiques. Utilisé par notebooks/05_comparaison
# (copie intégrée) et par report/build_report.py.
# =====================================================================
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

PIPELINE_ORDER = ["cpu_openvino", "cpu_torch_compile", "gpu_tensorrt", "gpu_torch_compile"]
SHORT = {"cpu_openvino": "CPU 1 · ONNX→OpenVINO", "cpu_torch_compile": "CPU 2 · torch.compile",
         "gpu_tensorrt": "GPU 1 · ONNX→TensorRT", "gpu_torch_compile": "GPU 2 · torch.compile"}
# Couleurs fixes par pipeline (palette catégorielle validée, ordre fixe) ; références en gris.
COLOR = {"cpu_openvino": "#257de0", "cpu_torch_compile": "#f47230",
         "gpu_tensorrt": "#00b894", "gpu_torch_compile": "#f2a600"}
REF_COLOR = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

matplotlib.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight", "hatch.linewidth": 0.8,
})

def load_results(results_dir="results"):
    data = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        d = json.load(open(f))
        if "variants" in d and d.get("pipeline") in PIPELINE_ORDER:
            for name in d["variants"]:
                npy = os.path.join(results_dir, f"{d['pipeline']}__{name}_logits.npy")
                d["variants"][name]["_logits_path"] = npy if os.path.exists(npy) else None
            data[d["pipeline"]] = d
    missing = [p for p in PIPELINE_ORDER if p not in data]
    print(f"Pipelines chargés : {list(data)}" + (f" | manquants : {missing}" if missing else ""))
    shas = {p: d["input_sha256"] for p, d in data.items()}
    if len(set(shas.values())) > 1:
        print("ATTENTION : les entrées diffèrent entre notebooks (empreintes) :", shas)
    return data

def variant_rows(data, dedupe_refs=True):
    """Une ligne par variante, dans l'ordre d'affichage. Avec dedupe_refs, une
    seule référence eager par plate-forme (celle du premier notebook)."""
    rows, seen_ref = [], set()
    for p in PIPELINE_ORDER:
        if p not in data: continue
        d = data[p]
        for name, v in d["variants"].items():
            is_ref = name == "pytorch_eager"
            if is_ref and dedupe_refs and d["platform"] in seen_ref: continue
            if is_ref: seen_ref.add(d["platform"])
            kind = "ref" if is_ref else ("main" if v["is_main"] else "alt")
            label = v["label"]
            if not is_ref and not v["is_main"]:
                label = f"{label}  [{SHORT[p].split(' ·')[0]}]"
            rows.append({"pipeline": p, "variant": name, "label": label, "kind": kind,
                         "platform": d["platform"], "v": v})
    return rows

def _m(v, k, f="mean"):
    s = v["summary"].get(k); return s[f] if s else np.nan

def summary_table(data, dedupe_refs=False):
    out = []
    for r in variant_rows(data, dedupe_refs=dedupe_refs):
        v = r["v"]
        out.append({
            "Plate-forme": r["platform"], "Pipeline": SHORT[r["pipeline"]], "Variante": v["label"],
            "Principal": v["is_main"],
            "Débit (img/s)": _m(v, "throughput_img_s"), "Débit σ": _m(v, "throughput_img_s", "std"),
            "Débit min": _m(v, "throughput_img_s", "min"), "Débit max": _m(v, "throughput_img_s", "max"),
            "Débit CV %": _m(v, "throughput_img_s", "cv_pct"),
            "Latence lot (ms)": _m(v, "batch_latency_ms"), "Latence lot σ": _m(v, "batch_latency_ms", "std"),
            "Latence unitaire (ms)": _m(v, "latency_bs1_ms"), "Latence unitaire σ": _m(v, "latency_bs1_ms", "std"),
            "Latence unit. min": _m(v, "latency_bs1_ms", "min"), "Latence unit. max": _m(v, "latency_bs1_ms", "max"),
            "Latence p95 (ms)": _m(v, "latency_bs1_p95_ms"),
            "Énergie/img (mJ)": 1e3 * _m(v, "energy_per_img_J"), "Énergie σ (mJ)": 1e3 * _m(v, "energy_per_img_J", "std"),
            "Énergie nette/img (mJ)": 1e3 * _m(v, "energy_per_img_net_J"),
            "Puissance (W)": _m(v, "avg_power_W"), "Énergie mesurée": v.get("energy_measured"),
            "Top-1 (%)": 100 * v["accuracy_top1"], "Accord réf. (%)": v.get("agreement_vs_ref_pct", np.nan),
            "Écart max logits": v.get("max_abs_logit_diff_vs_ref", np.nan),
            "Préparation (s)": v.get("prep_time_s") or np.nan, "Exécutions (n)": len(v["runs"]),
        })
    return pd.DataFrame(out)

# ---------------- graphiques ----------------
def _style(r):
    if r["kind"] == "ref":  return dict(color=REF_COLOR, hatch=None, edgecolor="white")
    if r["kind"] == "main": return dict(color=COLOR[r["pipeline"]], hatch=None, edgecolor="white")
    return dict(color=COLOR[r["pipeline"]], hatch="////", edgecolor="white", alpha=0.55)

def nfmt(x):
    if not np.isfinite(x): return "n/d"
    if abs(x) >= 100: return f"{x:,.0f}".replace(",", "\u202f")
    if abs(x) >= 10: return f"{x:.1f}"
    return f"{x:.3g}"

class _F:
    def format(self, x): return nfmt(x)

def _hbar(ax, rows, key, scale=1.0, log=False, fmt=_F(), unit="", title="", std=True):
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        s = r["v"]["summary"].get(key)
        if not s: continue
        m, e = s["mean"] * scale, s["std"] * scale
        ax.barh(yi, m, height=0.62, **_style(r), linewidth=0.5)
        if std: ax.errorbar(m, yi, xerr=e, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        ax.text(m + (e if std else 0), yi, "  " + fmt.format(m) + (f" ± {fmt.format(e)}" if std else "") + unit,
                va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    if log: ax.set_xscale("log")
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.set_title(title, loc="left")
    xmax = ax.get_xlim()[1]; ax.set_xlim(right=xmax * (3 if log else 1.3))
    # séparation CPU / GPU
    plats = [r["platform"] for r in rows]
    if "CPU" in plats and "GPU" in plats:
        k = plats.index("GPU"); ax.axhline(y[k] + 0.5, color="#bbbbbb", linewidth=0.8, linestyle="--")

def _legend(fig, rows):
    from matplotlib.patches import Patch
    handles, seen = [], set()
    for r in rows:
        key = (r["pipeline"] if r["kind"] != "ref" else "ref", r["kind"])
        if key in seen: continue
        seen.add(key)
        name = "Référence PyTorch eager" if r["kind"] == "ref" else SHORT[r["pipeline"]] + (" (variante)" if r["kind"] == "alt" else "")
        st = _style(r); st["facecolor"] = st.pop("color")
        handles.append(Patch(**st, label=name))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))

def fig_throughput(data, path):
    rows = variant_rows(data)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    _hbar(ax, rows, "throughput_img_s", log=True, unit=" img/s",
          title=f"Débit de traitement (images/s, lots de {list(data.values())[0]['config']['batch_size']}) : moyenne ± écart-type, échelle log")
    _legend(fig, rows); fig.subplots_adjust(bottom=0.2); fig.savefig(path); return fig

def fig_latency(data, path):
    rows = variant_rows(data)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.6), sharey=True)
    _hbar(axes[0], rows, "latency_bs1_ms", log=True, unit=" ms", title="Latence unitaire (lot de 1, ms)")
    _hbar(axes[1], rows, "batch_latency_ms", log=True, unit=" ms",
          title=f"Latence par lot de {list(data.values())[0]['config']['batch_size']} images (ms)")
    _legend(fig, rows); fig.subplots_adjust(bottom=0.2, wspace=0.35); fig.savefig(path); return fig

def fig_accuracy(data, path):
    rows = variant_rows(data)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        acc = 100 * r["v"]["accuracy_top1"]
        ax.barh(yi, acc, height=0.62, **_style(r), linewidth=0.5)
        agr = r["v"].get("agreement_vs_ref_pct")
        ax.text(acc, yi, f"  {acc:.0f} %" + (f"  (accord réf. {agr:.0f} %)" if agr is not None else "  (référence)"),
                va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_xlim(0, 130); ax.set_xticks(range(0, 101, 20)); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_title("Précision Top-1 sur les 50 images CIFAR-10 (%) et accord avec la référence eager", loc="left")
    _legend(fig, rows); fig.subplots_adjust(bottom=0.2); fig.savefig(path); return fig

def fig_energy(data, path):
    rows = [r for r in variant_rows(data) if "energy_per_img_J" in r["v"]["summary"]]
    for r in rows:
        if r["v"].get("energy_measured") is False and "estim" not in r["label"]:
            r["label"] += " (estimée)"
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.6), sharey=True)
    _hbar(axes[0], rows, "energy_per_img_J", scale=1e3, log=True, unit=" mJ", title="Énergie consommée par image (mJ, échelle log)")
    _hbar(axes[1], rows, "avg_power_W", unit=" W", title="Puissance moyenne pendant l'inférence (W)")
    _legend(fig, rows); fig.subplots_adjust(bottom=0.2, wspace=0.35); fig.savefig(path); return fig

def fig_variability(data, path):
    rows = variant_rows(data)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.6), sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(rows))[::-1]
    ax = axes[0]
    for yi, r in zip(y, rows):
        vals = np.array([run["throughput_img_s"] for run in r["v"]["runs"]])
        rel = 100 * (vals / vals.mean() - 1)
        jitter = np.linspace(-0.18, 0.18, len(rel)) if len(rel) > 1 else [0]
        st = _style(r)
        ax.scatter(rel, yi + np.asarray(jitter), s=22, color=st["color"], edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot([rel.min(), rel.max()], [yi, yi], color=TEXT2, linewidth=0.8, zorder=2)
    ax.axvline(0, color="#bbbbbb", linewidth=0.8)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_title("Débit de chaque exécution, écart à la moyenne (%)", loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax = axes[1]
    metrics = [("throughput_img_s", "débit", 0), ("latency_bs1_ms", "latence unit.", 1), ("energy_per_img_J", "énergie/img", 2)]
    h = 0.25
    shades = ["#4d4d4d", "#8c8c8c", "#c4c4c4"]
    for k, (key, name, i) in enumerate(metrics):
        cv = [r["v"]["summary"].get(key, {}).get("cv_pct", np.nan) for r in rows]
        ax.barh(y + (1 - k) * h, cv, height=h * 0.9, color=shades[i], label=name, edgecolor="white", linewidth=0.5)
        for yi, c in zip(y + (1 - k) * h, cv):
            if np.isfinite(c): ax.text(c, yi, f" {c:.1f}", va="center", fontsize=6.5)
    ax.set_title("Coefficient de variation σ/moyenne (%)", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.08); fig.savefig(path); return fig

def agreement_matrix(data):
    rows = [r for r in variant_rows(data, dedupe_refs=False)]
    names = [f"{SHORT[r['pipeline']].split(' ·')[0]} · {r['v']['label']}" for r in rows]
    preds = [np.array(r["v"]["cifar_predictions"]) for r in rows]
    n = len(rows); A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = 100 * (preds[i] == preds[j]).mean()
    # écart des logits par rapport à la référence CPU eager
    ref = next((r for r in rows if r["platform"] == "CPU" and r["kind"] == "ref"), rows[0])
    diffs = []
    ref_l = np.load(ref["v"]["_logits_path"]) if ref["v"].get("_logits_path") else None
    for r in rows:
        p = r["v"].get("_logits_path")
        diffs.append(float(np.abs(np.load(p) - ref_l).max()) if (p and ref_l is not None) else np.nan)
    return names, A, diffs, ref["v"]["label"]

def fig_agreement(data, path):
    names, A, diffs, refname = agreement_matrix(data)
    n = len(names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * n + 2.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    im = ax.imshow(A, cmap="Blues", vmin=min(80, A.min()), vmax=100)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{A[i,j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if A[i, j] > (min(80, A.min()) + 100) / 2 + 5 else TEXT)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=7)
    ax.set_title("Accord des prédictions CIFAR-10 entre variantes (%)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[1]
    y = np.arange(n)[::-1]
    d = np.array(diffs)
    ax.barh(y, np.where(d > 0, d, np.nan), color="#257de0", height=0.6)
    ax.set_xscale("log")
    pos = d[np.isfinite(d) & (d > 0)]
    ax.set_xlim(min(pos.min() / 5, 1e-7) if len(pos) else 1e-7, (pos.max() * 20) if len(pos) else 1)
    x0 = ax.get_xlim()[0]
    for yi, v in zip(y, d):
        txt = (f" {v:.1e}" if v > 0 else " 0 (identique)") if np.isfinite(v) else " n/d"
        ax.text(v if (np.isfinite(v) and v > 0) else x0, yi, txt, va="center", fontsize=7); ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
    ax.set_title(f"Écart absolu max des logits vs « {refname} » CPU", loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.9); fig.savefig(path); return fig

def fig_speedup(data, path):
    """Gain apporté par les couches d'optimisation : rapport à la référence eager de la même plate-forme."""
    rows = variant_rows(data)
    refs = {p: d["variants"]["pytorch_eager"] for p, d in data.items() if "pytorch_eager" in d["variants"]}
    rows = [r for r in rows if r["kind"] != "ref" and r["pipeline"] in refs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.6), sharey=True)
    for ax, key, title, inv in [(axes[0], "throughput_img_s", "Accélération du débit vs eager du même notebook (×)", False),
                                (axes[1], "latency_bs1_ms", "Réduction de la latence unitaire vs eager (×)", True)]:
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows):
            ref = refs[r["pipeline"]]["summary"].get(key); cur = r["v"]["summary"].get(key)
            if not ref or not cur: continue
            s = ref["mean"] / cur["mean"] if inv else cur["mean"] / ref["mean"]
            ax.barh(yi, s, height=0.62, **_style(r), linewidth=0.5)
            ax.text(s, yi, f"  ×{s:.2f}", va="center", fontsize=7.5)
        ax.axvline(1, color=TEXT2, linewidth=0.9)
        ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
        ax.set_title(title, loc="left"); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.2)
    _legend(fig, rows); fig.subplots_adjust(bottom=0.22, wspace=0.35); fig.savefig(path); return fig

def fig_prep(data, path):
    rows = [r for r in variant_rows(data) if r["v"].get("prep_time_s")]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.4))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        t = r["v"]["prep_time_s"]
        ax.barh(yi, t, height=0.62, **_style(r), linewidth=0.5)
        ax.text(t, yi, f"  {t:.1f} s", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(right=ax.get_xlim()[1] * 3)
    ax.set_title("Temps de préparation hors ligne (export ONNX + compilation / construction du moteur), s", loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    fig.savefig(path); return fig

FIGURES = [("fig1_debit.png", fig_throughput), ("fig2_latence.png", fig_latency),
           ("fig3_precision.png", fig_accuracy), ("fig4_energie.png", fig_energy),
           ("fig5_variabilite.png", fig_variability), ("fig6_accord_predictions.png", fig_agreement),
           ("fig7_acceleration.png", fig_speedup), ("fig8_preparation.png", fig_prep)]

def make_all_figures(data, out_dir="figures", show=False):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for fname, fn in FIGURES:
        p = os.path.join(out_dir, fname)
        try:
            fig = fn(data, p); paths[fname] = p
            if show: plt.show()
            else: plt.close(fig)
        except Exception as e:
            print(f"{fname} non généré : {type(e).__name__}: {e}")
            plt.close("all")
    print("Figures :", list(paths))
    return paths

def export_tables(data, out_dir="results"):
    df = summary_table(data)
    df.to_csv(os.path.join(out_dir, "synthese.csv"), index=False)
    cols = ["Pipeline", "Variante", "Débit (img/s)", "Débit σ", "Latence unitaire (ms)", "Latence unitaire σ",
            "Latence lot (ms)", "Énergie/img (mJ)", "Puissance (W)", "Top-1 (%)", "Accord réf. (%)"]
    md = df[cols].to_markdown(index=False, floatfmt=".2f") if _has_tabulate() else df[cols].to_string(index=False)
    open(os.path.join(out_dir, "synthese.md"), "w").write(md)
    return df

def _has_tabulate():
    try:
        import tabulate  # noqa
        return True
    except ImportError:
        return False
