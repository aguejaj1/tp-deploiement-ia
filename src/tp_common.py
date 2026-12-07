# =====================================================================
# BLOC COMMUN : identique dans les 4 notebooks de pipeline.
# (Source : src/tp_common.py. Les notebooks sont régénérés à partir de ce
#  fichier par tools/build_notebooks.py : modifier ce fichier, pas les
#  copies dans les notebooks, sinon la comparaison n'est plus équitable.)
# =====================================================================
import os, sys, json, time, gc, glob, hashlib, platform, threading, datetime, warnings, uuid
import numpy as np
import torch, torchvision
import torchvision.transforms as T

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------- Paramètres expérimentaux (communs) ----------------
SEED         = 0
N_IMAGES     = 50        # 50 images du jeu de test CIFAR-10 (5 par classe)
BATCH_SIZE   = 10        # même taille de lot pour tous les pipelines
N_WARMUP     = 10        # passages de chauffe non mesurés (JIT, autotuning, caches)
N_RUNS       = 5         # répétitions mesurées (>= 3 demandé par le sujet)
ENERGY_MIN_S = 3.0       # durée minimale d'une fenêtre de mesure d'énergie (s)
IMG_SIZE     = 224       # résolution d'entrée de ResNet-18
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
# Hypothèse utilisée uniquement si les compteurs RAPL ne sont pas lisibles (cas
# habituel sur Colab) : puissance d'un vCPU occupé à 100 %.
CPU_WATTS_PER_BUSY_VCPU = 10.0
RESULTS_DIR  = os.environ.get("TP_RESULTS_DIR", "results")
# Test hors-ligne (poids et images aléatoires) : à laisser désactivé sur Colab.
SMOKE_TEST   = os.environ.get("TP_SMOKE_TEST") == "1"
SESSION_ID   = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]

torch.manual_seed(SEED); np.random.seed(SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# ResNet-18 pré-entraîné prédit 1000 classes ImageNet. On regroupe les classes
# ImageNet correspondant à chaque classe CIFAR-10 et on somme leurs probabilités
# (classification "zéro-shot" sans ré-entraînement : le modèle reste celui
# demandé). Ce post-traitement est identique pour les 4 pipelines.
def _r(a, b): return list(range(a, b + 1))
IMAGENET_TO_CIFAR = {
    "airplane":   [404, 895, 908],                       # airliner, warplane, wing
    "automobile": [407, 436, 468, 511, 609, 627, 656, 661, 717, 751, 817],
    "bird":       _r(7, 24) + _r(80, 100) + _r(127, 146),
    "cat":        _r(281, 285),                          # chats domestiques
    "deer":       _r(350, 353),                          # pas de "cerf" dans ImageNet : bouquetin, bubale, impala, gazelle
    "dog":        _r(151, 268),
    "frog":       [30, 31, 32],
    "horse":      [339, 603],                            # sorrel, horse cart
    "ship":       [403, 472, 484, 510, 554, 576, 625, 628, 724, 780, 814, 833, 871, 914],
    "truck":      [555, 569, 675, 734, 864, 867],
}
_GROUPS = [np.array(IMAGENET_TO_CIFAR[c]) for c in CIFAR10_CLASSES]

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def cifar_predict(logits):
    """logits ImageNet (N,1000) -> classe CIFAR-10 prédite (N,)"""
    p = softmax(np.asarray(logits, dtype=np.float64))
    scores = np.stack([p[:, g].sum(axis=1) for g in _GROUPS], axis=1)
    return scores.argmax(axis=1)

# ---------------- Données ----------------
preprocess = T.Compose([
    # 32x32 -> 224x224 directement : le "Resize(256)+CenterCrop(224)" d'ImageNet
    # rognerait une partie déjà minuscule de l'image.
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
    T.ToTensor(),                                   # [0,255] -> [0,1]
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),       # normalisation du pré-entraînement
])

def load_cifar_subset(n=N_IMAGES):
    """Sous-ensemble déterministe : les n/10 premières images de chaque classe
    du jeu de test CIFAR-10 (ordre des indices). Identique partout."""
    per_class = n // 10
    if SMOKE_TEST:
        from PIL import Image
        rng = np.random.default_rng(SEED)
        labels = [c for c in range(10) for _ in range(per_class)]
        images = [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in labels]
        return images, np.array(labels), list(range(n))
    ds = torchvision.datasets.CIFAR10(root="data", train=False, download=True)
    chosen = {c: [] for c in range(10)}
    for i, y in enumerate(ds.targets):
        if len(chosen[y]) < per_class:
            chosen[y].append(i)
        if all(len(v) == per_class for v in chosen.values()):
            break
    indices = sorted(i for v in chosen.values() for i in v)
    images = [ds[i][0] for i in indices]
    labels = np.array([ds.targets[i] for i in indices])
    return images, labels, indices

def load_data():
    images, labels, indices = load_cifar_subset()
    X = torch.stack([preprocess(im) for im in images]).contiguous()   # (50,3,224,224) float32
    sha = hashlib.sha256(X.numpy().tobytes()).hexdigest()[:16]
    print(f"Données : X={tuple(X.shape)} {X.dtype}, {len(labels)} étiquettes, "
          f"empreinte SHA-256 des entrées = {sha}")
    return images, X, labels, indices, sha

def make_batches(X, batch_size=BATCH_SIZE):
    return [X[i:i + batch_size] for i in range(0, len(X), batch_size)]

def make_singles(X):
    return [X[i:i + 1] for i in range(len(X))]

# ---------------- Modèle ----------------
def load_model():
    from torchvision.models import resnet18, ResNet18_Weights
    if SMOKE_TEST:
        return resnet18(weights=None).eval()
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()

def export_onnx(model, path="resnet18.onnx", opset=17):
    """Export PyTorch -> ONNX avec axe de lot dynamique (exporteur TorchScript)."""
    model = model.cpu().eval()
    dummy = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    t0 = time.perf_counter()
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=opset,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    try:
        torch.onnx.export(model, (dummy,), path, dynamo=False, **kwargs)
    except TypeError:            # anciennes versions sans l'argument dynamo
        torch.onnx.export(model, (dummy,), path, **kwargs)
    dt = time.perf_counter() - t0
    import onnx
    m = onnx.load(path); onnx.checker.check_model(m)
    ops = {}
    for node in m.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    print(f"ONNX exporté en {dt:.2f} s -> {path} ({os.path.getsize(path)/1e6:.1f} Mo), "
          f"opset {opset}, {len(m.graph.node)} nœuds : {dict(sorted(ops.items(), key=lambda kv: -kv[1]))}")
    return path, dt, len(m.graph.node)

# ---------------- Énergie ----------------
class CpuEnergyMeter:
    """Compteurs RAPL (package) si lisibles, sinon estimation :
    énergie = temps CPU consommé par le processus x CPU_WATTS_PER_BUSY_VCPU."""
    def __init__(self):
        self.rapl = []
        for p in sorted(glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj")):
            if p.count(":") == 1:
                try:
                    open(p).read(); self.rapl.append(p)
                except Exception:
                    pass
        self.measured = bool(self.rapl)
        self.method = ("RAPL (mesure)" if self.measured else
                       f"estimation : temps CPU x {CPU_WATTS_PER_BUSY_VCPU:g} W/vCPU")
    def _read(self):
        return sum(int(open(p).read()) for p in self.rapl) / 1e6 if self.rapl else 0.0
    def start(self):
        self.t0, self.c0, self.e0 = time.perf_counter(), time.process_time(), self._read()
    def stop(self):
        dt = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        e = (self._read() - self.e0) if self.measured else cpu * CPU_WATTS_PER_BUSY_VCPU
        return {"energy_J": e, "avg_power_W": e / dt, "duration_s": dt, "cpu_time_s": cpu}

class GpuEnergyMeter:
    """NVML : compteur d'énergie cumulée (Volta et plus récents) ou intégration
    de la puissance échantillonnée toutes les 5 ms."""
    def __init__(self, interval=0.005):
        import pynvml
        self.nv = pynvml; pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0); self.interval = interval
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h); self.counter = True
        except Exception:
            self.counter = False
        self.measured = True
        self.method = "NVML " + ("compteur d'énergie" if self.counter else "intégration de la puissance")
    def power_W(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0
    def idle_power(self, seconds=2.0):
        torch.cuda.synchronize(); time.sleep(0.5)
        s = []; t = time.perf_counter()
        while time.perf_counter() - t < seconds:
            s.append(self.power_W()); time.sleep(0.02)
        return float(np.mean(s))
    def _loop(self):
        while not self._stop.is_set():
            self.samples.append((time.perf_counter(), self.power_W())); time.sleep(self.interval)
    def start(self):
        self.samples = []; self._stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()
        self.e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.counter else 0
        self.t0 = time.perf_counter()
    def stop(self):
        dt = time.perf_counter() - self.t0
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.counter else 0
        self._stop.set(); self.th.join()
        if self.counter:
            e = (e1 - self.e0) / 1000.0              # mJ -> J
        else:
            t = np.array([s[0] for s in self.samples]); p = np.array([s[1] for s in self.samples])
            e = float(np.trapezoid(p, t)) if len(t) > 1 else p.mean() * dt
        peak = max((s[1] for s in self.samples), default=float("nan"))
        return {"energy_J": e, "avg_power_W": e / dt, "peak_power_W": peak, "duration_s": dt}

# ---------------- Mesures ----------------
METRICS = {   # clé : (libellé, unité)
    "throughput_img_s":         ("Débit (lots de %d)" % BATCH_SIZE, "images/s"),
    "total_time_ms":            ("Temps total pour 50 images", "ms"),
    "batch_latency_ms":         ("Latence par lot de %d" % BATCH_SIZE, "ms"),
    "latency_bs1_ms":           ("Latence unitaire (lot de 1), moyenne", "ms"),
    "latency_bs1_p50_ms":       ("Latence unitaire, médiane", "ms"),
    "latency_bs1_p95_ms":       ("Latence unitaire, 95e centile", "ms"),
    "sustained_throughput_img_s": ("Débit soutenu (fenêtre énergie)", "images/s"),
    "avg_power_W":              ("Puissance moyenne", "W"),
    "energy_per_img_J":         ("Énergie par image", "J/image"),
    "energy_per_img_net_J":     ("Énergie par image au-dessus du repos", "J/image"),
}

def summarize(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return None
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    mean = float(a.mean())
    return {"mean": mean, "std": std, "min": float(a.min()), "max": float(a.max()),
            "cv_pct": 100.0 * std / mean if mean else float("nan"), "n": int(len(a))}

def no_sync():
    pass

def run_benchmark(label, infer, batches, singles, sync=no_sync, energy_meter=None,
                  idle_power_W=None, n_runs=N_RUNS, n_warmup=N_WARMUP):
    """Mesure un pipeline. `infer(x)` lance une inférence sur un lot déjà
    préparé (au bon format et sur le bon périphérique) ; `sync()` attend la
    fin des calculs asynchrones (GPU). Une "exécution" contient :
      1. un passage des 50 images par lots de BATCH_SIZE, synchronisé à la fin -> débit
      2. un passage lot par lot, synchronisé après chaque lot          -> latence par lot
      3. 50 inférences d'une seule image                                -> latence unitaire
      4. une boucle >= ENERGY_MIN_S sur le jeu complet                  -> énergie, puissance"""
    n_img = sum(len(b) for b in batches)
    print(f"[{label}] chauffe ({n_warmup} passages)...", end=" ", flush=True)
    for _ in range(n_warmup):
        for b in batches: infer(b)
        for s in singles[:5]: infer(s)
    sync(); print("ok")
    runs = []
    for r in range(n_runs):
        gc.collect(); time.sleep(0.5)
        # 1. débit
        sync(); t0 = time.perf_counter()
        for b in batches: infer(b)
        sync(); total = time.perf_counter() - t0
        # 2. latence par lot
        lat_b = []
        for b in batches:
            t = time.perf_counter(); infer(b); sync(); lat_b.append(time.perf_counter() - t)
        # 3. latence unitaire
        lat_1 = []
        for s in singles:
            t = time.perf_counter(); infer(s); sync(); lat_1.append(time.perf_counter() - t)
        lat_1 = np.array(lat_1) * 1e3
        run = {"run": len(runs) + 1, "session": SESSION_ID,
               "throughput_img_s": n_img / total, "total_time_ms": total * 1e3,
               "batch_latency_ms": float(np.mean(lat_b) * 1e3),
               "latency_bs1_ms": float(lat_1.mean()),
               "latency_bs1_p50_ms": float(np.percentile(lat_1, 50)),
               "latency_bs1_p95_ms": float(np.percentile(lat_1, 95))}
        # 4. énergie
        if energy_meter is not None:
            n_done = 0; sync(); energy_meter.start(); t = time.perf_counter()
            while n_done == 0 or time.perf_counter() - t < ENERGY_MIN_S:
                for b in batches: infer(b)
                sync(); n_done += n_img
            e = energy_meter.stop()
            run.update({"sustained_throughput_img_s": n_done / e["duration_s"],
                        "avg_power_W": e["avg_power_W"],
                        "energy_per_img_J": e["energy_J"] / n_done})
            if idle_power_W is not None:
                run["energy_per_img_net_J"] = max(e["energy_J"] - idle_power_W * e["duration_s"], 0) / n_done
        runs.append(run)
        print(f"  exécution {r+1}/{n_runs} : {run['throughput_img_s']:8.1f} img/s | "
              f"lot {run['batch_latency_ms']:7.2f} ms | unitaire {run['latency_bs1_ms']:6.2f} ms"
              + (f" | {run['energy_per_img_J']*1e3:7.2f} mJ/img, {run['avg_power_W']:5.1f} W"
                 if "energy_per_img_J" in run else ""))
    return runs

def collect_logits(infer, batches, to_numpy):
    """Sorties du pipeline sur les 50 images (hors chronométrage)."""
    return np.concatenate([np.array(to_numpy(infer(b)), dtype=np.float32, copy=True) for b in batches])

def make_variant(label, runs, logits, labels, is_main=False, prep_time_s=None,
                 ref_logits=None, energy_method=None, energy_measured=None, extra=None):
    preds = cifar_predict(logits)
    v = {"label": label, "is_main": is_main, "prep_time_s": prep_time_s, "runs": runs,
         "summary": {k: summarize([r.get(k) for r in runs]) for k in METRICS},
         "accuracy_top1": float((preds == labels).mean()),
         "cifar_predictions": preds.tolist(),
         "imagenet_top1": logits.argmax(1).tolist(),
         "energy_method": energy_method, "energy_measured": energy_measured}
    v["summary"] = {k: s for k, s in v["summary"].items() if s is not None}
    if ref_logits is not None:
        v["agreement_vs_ref_pct"] = float(100 * (cifar_predict(ref_logits) == preds).mean())
        v["imagenet_agreement_vs_ref_pct"] = float(100 * (ref_logits.argmax(1) == logits.argmax(1)).mean())
        v["max_abs_logit_diff_vs_ref"] = float(np.abs(ref_logits - logits).max())
    if extra: v.update(extra)
    print(f"[{label}] précision Top-1 (CIFAR-10) = {100*v['accuracy_top1']:.1f} %"
          + (f" | accord avec la référence = {v['agreement_vs_ref_pct']:.0f} %, "
             f"écart max des logits = {v['max_abs_logit_diff_vs_ref']:.2e}" if ref_logits is not None else ""))
    return v

def env_info(extra=None):
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "os": platform.platform(),
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    except Exception:
        info["cpu_model"] = platform.processor()
    if torch.cuda.is_available():
        info.update({"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()})
    if extra: info.update(extra)
    return info

def save_results(pipeline_id, title, platform_name, variants, sha, indices, labels, env_extra=None):
    """Écrit results/<pipeline_id>.json et les logits (.npy). Si le fichier existe
    déjà (exécution précédente, p. ex. stockée sur Google Drive) avec les mêmes
    entrées, les nouvelles exécutions sont AJOUTÉES aux anciennes : on peut ainsi
    cumuler des exécutions réellement indépendantes (redémarrage du runtime)."""
    path = os.path.join(RESULTS_DIR, f"{pipeline_id}.json")
    if os.path.exists(path):
        old = json.load(open(path))
        if old.get("input_sha256") == sha:
            for name, v in variants.items():
                if name in old["variants"]:
                    v["runs"] = old["variants"][name]["runs"] + v["runs"]
                    for i, r in enumerate(v["runs"]): r["run"] = i + 1
                    v["summary"] = {k: s for k, s in ((k, summarize([r.get(k) for r in v["runs"]])) for k in METRICS) if s}
            print(f"Fusion avec {path} : exécutions cumulées sur plusieurs sessions.")
    payload = {"pipeline": pipeline_id, "title": title, "platform": platform_name,
               "date": datetime.datetime.now().isoformat(timespec="seconds"),
               "smoke_test": SMOKE_TEST, "input_sha256": sha,
               "config": {"n_images": N_IMAGES, "batch_size": BATCH_SIZE, "n_warmup": N_WARMUP,
                          "n_runs_per_session": N_RUNS, "energy_min_s": ENERGY_MIN_S, "img_size": IMG_SIZE,
                          "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "seed": SEED},
               "image_indices": list(map(int, indices)), "labels": list(map(int, labels)),
               "env": env_info(env_extra), "variants": variants}
    for name, v in variants.items():
        if "_logits" in v:
            np.save(os.path.join(RESULTS_DIR, f"{pipeline_id}__{name}_logits.npy"), v.pop("_logits"))
    json.dump(payload, open(path, "w"), indent=1)
    print(f"Résultats enregistrés : {path}")
    return payload

def print_summary(variants):
    keys = ["throughput_img_s", "batch_latency_ms", "latency_bs1_ms", "energy_per_img_J", "avg_power_W"]
    head = f"{'variante':34s}" + "".join(f"{k:>26s}" for k in keys) + f"{'Top-1':>8s}"
    print(head); print("-" * len(head))
    for v in variants.values():
        row = f"{v['label'][:34]:34s}"
        for k in keys:
            s = v["summary"].get(k)
            row += f"{s['mean']:>15.3f} ± {s['std']:<8.3f}" if s else f"{'—':>26s}"
        print(row + f"{100*v['accuracy_top1']:>7.1f}%")

def plot_variants(variants, title):
    """Graphique rapide propre au notebook (la comparaison complète est dans 05)."""
    import matplotlib.pyplot as plt
    names = list(variants)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ["throughput_img_s", "latency_bs1_ms", "energy_per_img_J"]):
        vals = [variants[n]["summary"].get(key) for n in names]
        m = [s["mean"] if s else 0 for s in vals]; e = [s["std"] if s else 0 for s in vals]
        colors = ["#257de0" if variants[n]["is_main"] else "#9c9c9c" for n in names]
        bars = ax.bar(range(len(names)), m, yerr=e, capsize=4, color=colors, width=0.6)
        ax.bar_label(bars, labels=[f"{x:.3g}" for x in m], padding=3, fontsize=8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([variants[n]["label"] for n in names], rotation=20, ha="right", fontsize=8)
        ax.set_title(f"{METRICS[key][0]} ({METRICS[key][1]})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
    fig.suptitle(title + "  (bleu = pipeline étudié, gris = référence ; barres = écart-type)")
    fig.tight_layout(); plt.show()

def download_results():
    """Crée un zip du dossier results/ à déposer dans le dépôt, et le propose au
    téléchargement (Colab : téléchargement direct ; Kaggle / Jupyter : lien)."""
    import shutil
    zip_path = shutil.make_archive("results_" + SESSION_ID, "zip", RESULTS_DIR)
    print("Archive créée :", os.path.abspath(zip_path))
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:      # vrai Colab
        try:
            from google.colab import files
            files.download(zip_path); return
        except Exception:
            pass
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        print(f"Kaggle : télécharger {os.path.basename(zip_path)} depuis le panneau de droite "
              "(Output → /kaggle/working → ⋮ → Download ; cliquer sur ↻ si le fichier n'apparaît pas).")
        return
    try:
        from IPython.display import FileLink, display
        display(FileLink(os.path.basename(zip_path)))
    except Exception:
        pass
