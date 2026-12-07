"""Génère les notebooks du TP à partir de src/tp_common.py (bloc commun) et des
cellules propres à chaque pipeline. Usage : python tools/build_notebooks.py"""
import os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = open(os.path.join(ROOT, "src", "tp_common.py"), encoding="utf-8").read()

def md(s): return nbf.v4.new_markdown_cell(s.strip("\n"))
def code(s): return nbf.v4.new_code_cell(s.strip("\n"))

def notebook(cells, gpu=False):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "colab": {"provenance": []}}
    if gpu:
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"]["gpuType"] = "T4"
    nb.cells = cells
    return nb

COMMON_MD = md("""
## 1. Bloc commun (identique dans les 4 notebooks)
Paramètres expérimentaux, chargement des 50 images, prétraitement, modèle, post-traitement
ImageNet → CIFAR-10, outils de mesure (temps, énergie, statistiques) et sauvegarde des résultats.
**Ne pas modifier ce bloc dans un seul notebook** : c'est ce qui garantit des conditions comparables.
""")

DATA_CELLS = [
    md("## 2. Données : 50 images du jeu de test CIFAR-10 (5 par classe)"),
    code("""
images, X, labels, indices, INPUT_SHA = load_data()
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 10, figsize=(15, 3.4))
for k, ax in enumerate(axes.flat):
    ax.imshow(images[k]); ax.set_title(CIFAR10_CLASSES[labels[k]], fontsize=8); ax.axis("off")
fig.suptitle("20 premières images du sous-ensemble (originales 32×32)"); plt.show()
print("Images par classe :", np.bincount(labels, minlength=10).tolist())
print("Indices CIFAR-10 utilisés :", indices)
"""),
]

FOOTER = [
    md("## Sauvegarde et téléchargement des résultats\n"
       "Le fichier `results/<pipeline>.json` (+ les logits `.npy`) est à placer dans le dossier `results/` "
       "du dépôt, puis le notebook `05_comparaison.ipynb` produit les graphiques comparatifs.\n\n"
       "*Exécutions indépendantes* : pour cumuler des exécutions issues de sessions différentes "
       "(redémarrage du runtime), monter Google Drive et définir `TP_RESULTS_DIR` avant le bloc commun, "
       "par exemple `os.environ['TP_RESULTS_DIR'] = '/content/drive/MyDrive/tp_deploiement/results'` ; "
       "les nouvelles exécutions sont alors ajoutées aux précédentes."),
    code("download_results()"),
]

def install_cell(pkgs):
    return code(f"""
# Installation des dépendances (Colab)
%pip install -q {pkgs}
""")

# =====================================================================
# 01 : CPU, PyTorch -> ONNX -> OpenVINO -> CPU
# =====================================================================
nb1 = notebook([
    md("""
# Pipeline CPU n°1 : PyTorch → ONNX → OpenVINO Runtime → CPU

| Couche | Composant dans ce pipeline |
|---|---|
| Haut niveau | PyTorch : ResNet-18 pré-entraîné sur ImageNet (torchvision) |
| Format du modèle | ONNX (opset 17, axe de lot dynamique) |
| Middle level | OpenVINO Runtime : conversion en représentation interne, fusions d'opérateurs, choix des kernels |
| Bas niveau | Kernels CPU optimisés (oneDNN, AVX2/AVX-512) |
| Matériel | CPU de Google Colab |

**Exécution** : runtime Colab **CPU** (*Exécution → Modifier le type d'exécution → CPU*), puis *Tout exécuter*.
Le notebook mesure aussi PyTorch en mode *eager* sur le même CPU comme **référence** : elle sert à vérifier
que les prédictions ne changent pas et à quantifier ce qu'apportent ONNX + OpenVINO.
"""),
    install_cell("onnx onnxscript openvino"),
    COMMON_MD, code(COMMON),
    md("## Matériel et threads\nTous les pipelines CPU utilisent le même nombre de threads (= nombre de vCPU)."),
    code("""
!lscpu | grep -E "Model name|^CPU\\(s\\)|Thread|Flags" | cut -c1-200
N_THREADS = os.cpu_count()
torch.set_num_threads(N_THREADS)
print("Threads utilisés :", N_THREADS, "| GPU visible :", torch.cuda.is_available())
"""),
    *DATA_CELLS,
    md("## 3. Haut niveau : modèle PyTorch et référence *eager* (CPU, FP32)"),
    code("""
model = load_model()
cpu_meter = CpuEnergyMeter()
print("Méthode d'énergie CPU :", cpu_meter.method)

batches_t, singles_t = make_batches(X), make_singles(X)

@torch.inference_mode()
def torch_infer(x):
    return model(x)

variants = {}
runs = run_benchmark("PyTorch eager CPU", torch_infer, batches_t, singles_t, energy_meter=cpu_meter)
ref_logits = collect_logits(torch_infer, batches_t, lambda y: y.numpy())
variants["pytorch_eager"] = make_variant("PyTorch eager (réf.)", runs, ref_logits, labels,
                                         energy_method=cpu_meter.method, energy_measured=cpu_meter.measured)
variants["pytorch_eager"]["_logits"] = ref_logits
"""),
    md("""
## 4. Format du modèle : export ONNX
L'export trace le graphe de calcul du modèle et l'écrit dans un format standard, indépendant du framework.
"""),
    code("onnx_path, t_export, n_onnx_nodes = export_onnx(model, 'resnet18.onnx')"),
    md("""
## 5. Middle level : OpenVINO Runtime
`read_model` convertit le graphe ONNX dans la représentation interne d'OpenVINO ; `compile_model` applique
les transformations dépendantes du matériel (fusion Conv+BatchNorm+ReLU, choix de la disposition mémoire,
sélection des kernels oneDNN) et produit un modèle exécutable sur le CPU. La précision est forcée en **FP32**
pour rester comparable aux autres pipelines (sur les CPU avec AMX/AVX512-BF16, OpenVINO passerait sinon en BF16).
"""),
    code("""
import openvino as ov
core = ov.Core()
print("OpenVINO", ov.__version__, "| périphériques :", core.available_devices,
      "|", core.get_property("CPU", "FULL_DEVICE_NAME"))
t0 = time.perf_counter()
ov_model = core.read_model(onnx_path)
compiled = core.compile_model(ov_model, "CPU", {
    "PERFORMANCE_HINT": "LATENCY",
    "INFERENCE_PRECISION_HINT": "f32",
    "INFERENCE_NUM_THREADS": N_THREADS,
})
t_compile = time.perf_counter() - t0
print(f"Lecture + compilation OpenVINO : {t_compile:.2f} s")
print("Précision d'inférence :", compiled.get_property("INFERENCE_PRECISION_HINT"))

# Effet des optimisations : graphe ONNX vs graphe réellement exécuté
runtime = compiled.get_runtime_model()
layer_types = {}
for op in runtime.get_ops():
    t = op.get_rt_info()["layerType"].astype(str) if "layerType" in op.get_rt_info() else op.get_type_name()
    layer_types[t] = layer_types.get(t, 0) + 1
print(f"Nœuds ONNX : {n_onnx_nodes}  ->  couches exécutées par OpenVINO : {len(runtime.get_ops())}")
print("Types de couches exécutées :", dict(sorted(layer_types.items(), key=lambda kv: -kv[1])))
"""),
    md("## 6. Bas niveau + matériel : mesures sur le CPU"),
    code("""
req = compiled.create_infer_request()
batches_np = [b.numpy() for b in batches_t]
singles_np = [s.numpy() for s in singles_t]

def ov_infer(x):
    req.infer({0: x})
    return req.get_output_tensor(0).data

runs = run_benchmark("OpenVINO CPU FP32", ov_infer, batches_np, singles_np, energy_meter=cpu_meter)
ov_logits = collect_logits(ov_infer, batches_np, lambda y: y)
variants["openvino_fp32"] = make_variant("ONNX → OpenVINO (FP32)", runs, ov_logits, labels, is_main=True,
                                         prep_time_s=t_export + t_compile, ref_logits=ref_logits,
                                         energy_method=cpu_meter.method, energy_measured=cpu_meter.measured,
                                         extra={"n_graph_nodes_before": n_onnx_nodes,
                                                "n_graph_nodes_after": len(runtime.get_ops())})
variants["openvino_fp32"]["_logits"] = ov_logits
"""),
    md("## 7. Synthèse du pipeline"),
    code("""
print_summary(variants)
plot_variants(variants, "Pipeline CPU n°1 : ONNX → OpenVINO")
save_results("cpu_openvino", "CPU n°1 : PyTorch → ONNX → OpenVINO → CPU", "CPU", variants,
             INPUT_SHA, indices, labels, env_extra={"openvino": ov.__version__, "threads": N_THREADS})
"""),
    *FOOTER,
])

# =====================================================================
# 02 : CPU, PyTorch -> TorchScript / torch.compile -> CPU
# =====================================================================
nb2 = notebook([
    md("""
# Pipeline CPU n°2 : PyTorch → TorchScript / torch.compile → CPU

| Couche | Composant dans ce pipeline |
|---|---|
| Haut niveau | PyTorch : ResNet-18 pré-entraîné sur ImageNet |
| Format du modèle | Graphe PyTorch 2 capturé par TorchDynamo (FX) → **Inductor** ; variante TorchScript (trace + freeze) |
| Middle level | Compilation et optimisation du graphe par PyTorch : gel des poids, repliement Conv+BN, fusions, génération de code |
| Bas niveau | Kernels C++/OpenMP générés par Inductor + convolutions oneDNN (mkldnn) |
| Matériel | CPU de Google Colab |

**Exécution** : runtime Colab **CPU**, puis *Tout exécuter*. Trois variantes sont mesurées :
PyTorch *eager* (référence), TorchScript, et `torch.compile` (pipeline principal étudié).
"""),
    COMMON_MD, code(COMMON),
    md("## Matériel et threads"),
    code("""
!lscpu | grep -E "Model name|^CPU\\(s\\)|Thread" | cut -c1-200
N_THREADS = os.cpu_count()
torch.set_num_threads(N_THREADS)
print("Threads :", N_THREADS, "| oneDNN (mkldnn) disponible :", torch.backends.mkldnn.is_available())
print("\\n".join(l for l in torch.__config__.show().splitlines() if any(k in l for k in ["CPU capability", "MKL", "oneDNN", "OpenMP"])))
"""),
    *DATA_CELLS,
    md("## 3. Haut niveau : modèle PyTorch et référence *eager*"),
    code("""
model = load_model()
cpu_meter = CpuEnergyMeter()
print("Méthode d'énergie CPU :", cpu_meter.method)
batches_t, singles_t = make_batches(X), make_singles(X)

@torch.inference_mode()
def eager_infer(x):
    return model(x)

variants = {}
runs = run_benchmark("PyTorch eager CPU", eager_infer, batches_t, singles_t, energy_meter=cpu_meter)
ref_logits = collect_logits(eager_infer, batches_t, lambda y: y.numpy())
variants["pytorch_eager"] = make_variant("PyTorch eager (réf.)", runs, ref_logits, labels,
                                         energy_method=cpu_meter.method, energy_measured=cpu_meter.measured)
variants["pytorch_eager"]["_logits"] = ref_logits
"""),
    md("""
## 4. Format + middle level, variante A : TorchScript
`torch.jit.trace` enregistre les opérations exécutées sur un exemple et produit un graphe statique (format
TorchScript, sérialisable, exécutable sans Python). `torch.jit.freeze` intègre les poids comme constantes,
ce qui permet de **replier BatchNorm dans la convolution** ; `optimize_for_inference` applique les fusions
(Conv+ReLU…) et les conversions vers les kernels oneDNN.
"""),
    code("""
t0 = time.perf_counter()
with torch.inference_mode():
    traced = torch.jit.trace(model, batches_t[0])
n_ts_before = len(list(traced.inlined_graph.nodes()))
frozen = torch.jit.optimize_for_inference(torch.jit.freeze(traced.eval()))
t_ts = time.perf_counter() - t0
n_ts_after = len(list(frozen.graph.nodes()))
kinds = {}
for n in frozen.graph.nodes():
    kinds[n.kind()] = kinds.get(n.kind(), 0) + 1
print(f"TorchScript préparé en {t_ts:.2f} s | nœuds du graphe : {n_ts_before} -> {n_ts_after} après freeze/optimisation")
print({k: v for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]) if not k.startswith("prim::Constant")})
torch.jit.save(frozen, "resnet18_torchscript.pt")

@torch.inference_mode()
def ts_infer(x):
    return frozen(x)

runs = run_benchmark("TorchScript CPU", ts_infer, batches_t, singles_t, energy_meter=cpu_meter)
ts_logits = collect_logits(ts_infer, batches_t, lambda y: y.numpy())
variants["torchscript"] = make_variant("TorchScript (trace+freeze)", runs, ts_logits, labels,
                                       prep_time_s=t_ts, ref_logits=ref_logits,
                                       energy_method=cpu_meter.method, energy_measured=cpu_meter.measured,
                                       extra={"n_graph_nodes_before": n_ts_before, "n_graph_nodes_after": n_ts_after})
variants["torchscript"]["_logits"] = ts_logits
"""),
    md("""
## 5. Format + middle level, variante B (pipeline principal) : `torch.compile` (Inductor)
TorchDynamo capture le graphe Python en graphe FX ; AOTAutograd le normalise ; **Inductor** le fusionne et
génère du code C++/OpenMP vectorisé, les convolutions restant confiées à oneDNN. Avec `freezing=True`, les poids
sont traités comme des constantes (repliement Conv+BN, pré-empaquetage des poids oneDNN).
`dynamic=False` : un graphe spécialisé par forme d'entrée (lot de 10 et lot de 1), compilé une seule fois.
"""),
    code("""
import torch._dynamo, torch._inductor.config as inductor_config
inductor_config.freezing = True
torch._dynamo.reset()

expl = torch._dynamo.explain(model)(batches_t[0])
print(f"Capture TorchDynamo : {expl.graph_count} graphe(s), {expl.graph_break_count} rupture(s) de graphe, "
      f"{expl.op_count} opérations")

compiled_model = torch.compile(model, backend="inductor", dynamic=False)
t0 = time.perf_counter()
with torch.inference_mode():
    compiled_model(batches_t[0])
t_c10 = time.perf_counter() - t0
t0 = time.perf_counter()
with torch.inference_mode():
    compiled_model(singles_t[0])
t_c1 = time.perf_counter() - t0
print(f"Compilation Inductor : {t_c10:.1f} s (lot de {BATCH_SIZE}) + {t_c1:.1f} s (lot de 1)")

@torch.inference_mode()
def compiled_infer(x):
    return compiled_model(x)

runs = run_benchmark("torch.compile CPU", compiled_infer, batches_t, singles_t, energy_meter=cpu_meter)
tc_logits = collect_logits(compiled_infer, batches_t, lambda y: y.numpy())
variants["torch_compile"] = make_variant("torch.compile (Inductor)", runs, tc_logits, labels, is_main=True,
                                         prep_time_s=t_c10 + t_c1, ref_logits=ref_logits,
                                         energy_method=cpu_meter.method, energy_measured=cpu_meter.measured,
                                         extra={"dynamo_graphs": expl.graph_count, "graph_breaks": expl.graph_break_count})
variants["torch_compile"]["_logits"] = tc_logits
"""),
    md("## 6. Synthèse du pipeline"),
    code("""
print_summary(variants)
plot_variants(variants, "Pipeline CPU n°2 : TorchScript / torch.compile")
save_results("cpu_torch_compile", "CPU n°2 : PyTorch → TorchScript / torch.compile → CPU", "CPU", variants,
             INPUT_SHA, indices, labels, env_extra={"threads": N_THREADS})
"""),
    *FOOTER,
])

# =====================================================================
# 03 : GPU, PyTorch -> ONNX -> TensorRT -> CUDA/cuDNN -> GPU
# =====================================================================
GPU_CHECK = code("""
!nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
assert torch.cuda.is_available(), "Activer un GPU : Exécution → Modifier le type d'exécution → GPU (T4)"
torch.backends.cudnn.benchmark = True      # autotuning cuDNN autorisé pour toutes les variantes PyTorch
print(torch.cuda.get_device_name(0), "| CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version(),
      "| TF32 cuDNN :", torch.backends.cudnn.allow_tf32)
gpu_meter = GpuEnergyMeter()
IDLE_W = gpu_meter.idle_power()
print("Méthode d'énergie GPU :", gpu_meter.method, f"| puissance au repos : {IDLE_W:.1f} W")
sync = torch.cuda.synchronize
""")

nb3 = notebook([
    md("""
# Pipeline GPU n°1 : PyTorch → ONNX → TensorRT → CUDA/cuDNN → GPU

| Couche | Composant dans ce pipeline |
|---|---|
| Haut niveau | PyTorch : ResNet-18 pré-entraîné sur ImageNet |
| Format du modèle | ONNX (opset 17, axe de lot dynamique) |
| Middle level | TensorRT : analyse du graphe ONNX, fusion de couches, choix des tactiques (kernels) par mesure, FP32 et FP16 |
| Bas niveau | CUDA, cuDNN/cuBLAS et kernels propres à TensorRT |
| Matériel | GPU NVIDIA de Google Colab (T4) |

**Exécution** : runtime Colab **GPU (T4)**, puis *Tout exécuter*. Mesures : PyTorch *eager* sur GPU (référence),
TensorRT FP32 (pipeline principal, même précision que la référence) et TensorRT FP16 (option demandée).
Les entrées sont **déjà sur le GPU** avant le chronométrage (même convention dans les deux pipelines GPU) ;
le temps mesuré est celui de l'inférence, synchronisation comprise.
"""),
    code("""
# Installation : TensorRT correspondant à la version de CUDA de PyTorch
import torch
cu_major = torch.version.cuda.split(".")[0]
%pip install -q onnx onnxscript nvidia-ml-py tensorrt-cu{cu_major}
"""),
    COMMON_MD, code(COMMON),
    md("## Matériel"), GPU_CHECK,
    *DATA_CELLS,
    md("## 3. Haut niveau : modèle PyTorch et référence *eager* sur GPU (FP32)"),
    code("""
model = load_model()
model_gpu = load_model().cuda()
batches_g = [b.cuda().contiguous() for b in make_batches(X)]
singles_g = [s.cuda().contiguous() for s in make_singles(X)]

@torch.inference_mode()
def eager_infer(x):
    return model_gpu(x)

variants = {}
runs = run_benchmark("PyTorch eager GPU", eager_infer, batches_g, singles_g, sync=sync,
                     energy_meter=gpu_meter, idle_power_W=IDLE_W)
ref_logits = collect_logits(eager_infer, batches_g, lambda y: y.float().cpu().numpy())
variants["pytorch_eager"] = make_variant("PyTorch eager GPU (réf.)", runs, ref_logits, labels,
                                         energy_method=gpu_meter.method, energy_measured=True)
variants["pytorch_eager"]["_logits"] = ref_logits
"""),
    md("""
## 4. Format du modèle : export ONNX
Deux fichiers : `resnet18.onnx` en FP32 (même fonction que le pipeline CPU n°1) et `resnet18_fp16.onnx`, le même modèle
converti en demi-précision **avant** l'export. Depuis TensorRT 11, les réseaux sont « fortement typés » : la précision des
calculs vient des types du graphe ONNX (l'option `BuilderFlag.FP16` a été supprimée). Cette méthode fonctionne aussi avec TensorRT 10.
"""),
    code("""
import copy
onnx_path, t_export, n_onnx_nodes = export_onnx(model, 'resnet18.onnx')

# Variante FP16 : poids et activations en float16 dans le graphe ONNX
model_half = copy.deepcopy(model_gpu).half().eval()
t0 = time.perf_counter()
kw = dict(input_names=["input"], output_names=["logits"], opset_version=17, do_constant_folding=True,
          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
try:
    torch.onnx.export(model_half, (batches_g[0].half(),), "resnet18_fp16.onnx", dynamo=False, **kw)
except TypeError:
    torch.onnx.export(model_half, (batches_g[0].half(),), "resnet18_fp16.onnx", **kw)
t_export16 = time.perf_counter() - t0
import onnx; onnx.checker.check_model(onnx.load("resnet18_fp16.onnx"))
print(f"ONNX FP16 exporté en {t_export16:.2f} s -> resnet18_fp16.onnx")
del model_half
"""),
    md("""
## 5. Middle level : construction des moteurs TensorRT
Le *builder* lit le graphe ONNX, fusionne les couches (Conv+BN+ReLU+Add…), choisit pour chaque couche la
« tactique » (kernel CUDA/cuDNN ou kernel TensorRT) la plus rapide **en la mesurant sur ce GPU**, et sérialise
un moteur spécifique au matériel. Le profil d'optimisation couvre les lots de 1 à `BATCH_SIZE`.
"""),
    code("""
import tensorrt as trt
print("TensorRT", trt.__version__)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_file, fp16=False):
    \"\"\"fp16 indique seulement le nom du moteur : la précision vient du graphe ONNX (FP32 ou FP16).\"\"\"
    builder = trt.Builder(TRT_LOGGER)
    flags = 0 if int(trt.__version__.split(".")[0]) >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_file, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("\\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    inp = network.get_input(0)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, (1, 3, IMG_SIZE, IMG_SIZE), (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE),
                      (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE))
    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    t_build = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError("Échec de construction du moteur TensorRT")
    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(serialized)
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    n_layers = len(info.get("Layers", []))
    with open(f"resnet18_{'fp16' if fp16 else 'fp32'}.engine", "wb") as f:
        f.write(serialized)
    print(f"Moteur {'FP16' if fp16 else 'FP32'} : construit en {t_build:.1f} s | "
          f"{n_onnx_nodes} nœuds ONNX -> {n_layers} couches TensorRT")
    return engine, t_build, n_layers

class TrtRunner:
    \"\"\"Exécution d'un moteur TensorRT avec des tenseurs PyTorch déjà sur le GPU.\"\"\"
    def __init__(self, engine):
        self.engine = engine
        self.ctx = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inp = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        to_torch = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.in_dtype = to_torch[engine.get_tensor_dtype(self.inp)]
        self.out_dtype = to_torch[engine.get_tensor_dtype(self.out)]
        self.outputs = {}
    def __call__(self, x):
        n = x.shape[0]
        if n not in self.outputs:                      # tampons de sortie pré-alloués par taille de lot
            self.outputs[n] = torch.empty((n, 1000), device="cuda", dtype=self.out_dtype)
        y = self.outputs[n]
        self.ctx.set_input_shape(self.inp, tuple(x.shape))
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.out, y.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y

engine32, t_build32, n_layers32 = build_engine(onnx_path, fp16=False)
engine16, t_build16, n_layers16 = build_engine("resnet18_fp16.onnx", fp16=True)
"""),
    md("## 6. Bas niveau + matériel : mesures sur le GPU"),
    code("""
for name, engine, t_build, t_exp, n_layers, label, main in [
        ("tensorrt_fp32", engine32, t_build32, t_export, n_layers32, "ONNX → TensorRT (FP32)", True),
        ("tensorrt_fp16", engine16, t_build16, t_export16, n_layers16, "ONNX → TensorRT (FP16)", False)]:
    runner = TrtRunner(engine)
    bs = [b.to(runner.in_dtype) for b in batches_g]     # entrées FP16 pour le moteur FP16
    ss = [x.to(runner.in_dtype) for x in singles_g]
    runs = run_benchmark(label, runner, bs, ss, sync=sync,
                         energy_meter=gpu_meter, idle_power_W=IDLE_W)
    logits = collect_logits(runner, bs, lambda y: y.float().cpu().numpy())
    variants[name] = make_variant(label, runs, logits, labels, is_main=main,
                                  prep_time_s=t_exp + t_build, ref_logits=ref_logits,
                                  energy_method=gpu_meter.method, energy_measured=True,
                                  extra={"n_graph_nodes_before": n_onnx_nodes, "n_graph_nodes_after": n_layers})
    variants[name]["_logits"] = logits
"""),
    md("## 7. Synthèse du pipeline"),
    code("""
print_summary(variants)
plot_variants(variants, "Pipeline GPU n°1 : ONNX → TensorRT")
save_results("gpu_tensorrt", "GPU n°1 : PyTorch → ONNX → TensorRT → CUDA/cuDNN → GPU", "GPU", variants,
             INPUT_SHA, indices, labels, env_extra={"tensorrt": trt.__version__, "idle_power_W": IDLE_W})
"""),
    *FOOTER,
], gpu=True)

# =====================================================================
# 04 : GPU, PyTorch -> torch.compile / TorchScript -> CUDA -> GPU
# =====================================================================
nb4 = notebook([
    md("""
# Pipeline GPU n°2 : PyTorch → torch.compile / TorchScript → CUDA → GPU

| Couche | Composant dans ce pipeline |
|---|---|
| Haut niveau | PyTorch : ResNet-18 pré-entraîné sur ImageNet |
| Format du modèle | Graphe FX capturé par TorchDynamo → Inductor ; variante TorchScript |
| Middle level | Inductor : fusions d'opérateurs, kernels **Triton** générés et autotunés, CUDA Graphs (`max-autotune`) |
| Bas niveau | CUDA, cuDNN/cuBLAS (convolutions) et kernels Triton compilés |
| Matériel | GPU NVIDIA de Google Colab (T4) |

**Exécution** : runtime Colab **GPU (T4)**, puis *Tout exécuter* (la compilation `max-autotune` prend quelques minutes).
Variantes : *eager* (référence), TorchScript, `torch.compile` FP32 (pipeline principal) et `torch.compile` FP16
(pour comparer avec TensorRT FP16). Entrées déjà sur le GPU avant le chronométrage, comme dans le pipeline GPU n°1.
"""),
    install_cell("nvidia-ml-py"),
    COMMON_MD, code(COMMON),
    md("## Matériel"), GPU_CHECK,
    *DATA_CELLS,
    md("## 3. Haut niveau : modèle PyTorch et référence *eager* sur GPU (FP32)"),
    code("""
import copy
model_gpu = load_model().cuda()
batches_g = [b.cuda().contiguous() for b in make_batches(X)]
singles_g = [s.cuda().contiguous() for s in make_singles(X)]
to_np = lambda y: y.float().cpu().numpy()

@torch.inference_mode()
def eager_infer(x):
    return model_gpu(x)

variants = {}
runs = run_benchmark("PyTorch eager GPU", eager_infer, batches_g, singles_g, sync=sync,
                     energy_meter=gpu_meter, idle_power_W=IDLE_W)
ref_logits = collect_logits(eager_infer, batches_g, to_np)
variants["pytorch_eager"] = make_variant("PyTorch eager GPU (réf.)", runs, ref_logits, labels,
                                         energy_method=gpu_meter.method, energy_measured=True)
variants["pytorch_eager"]["_logits"] = ref_logits
"""),
    md("## 4. Variante A : TorchScript (trace + freeze + optimize_for_inference) sur GPU"),
    code("""
t0 = time.perf_counter()
with torch.inference_mode():
    traced = torch.jit.trace(model_gpu, batches_g[0])
    frozen = torch.jit.optimize_for_inference(torch.jit.freeze(traced.eval()))
    frozen(batches_g[0]); frozen(singles_g[0]); sync()      # premières exécutions (profilage JIT)
t_ts = time.perf_counter() - t0
print(f"TorchScript préparé en {t_ts:.2f} s")

@torch.inference_mode()
def ts_infer(x):
    return frozen(x)

runs = run_benchmark("TorchScript GPU", ts_infer, batches_g, singles_g, sync=sync,
                     energy_meter=gpu_meter, idle_power_W=IDLE_W)
logits = collect_logits(ts_infer, batches_g, to_np)
variants["torchscript"] = make_variant("TorchScript GPU", runs, logits, labels, prep_time_s=t_ts,
                                       ref_logits=ref_logits, energy_method=gpu_meter.method, energy_measured=True)
variants["torchscript"]["_logits"] = logits
"""),
    md("""
## 5. Variante B (pipeline principal) : `torch.compile`, mode `max-autotune`
Inductor fusionne les opérations élémentaires (BN, ReLU, additions résiduelles) en kernels **Triton**, essaie
plusieurs implémentations des convolutions/GEMM (cuDNN, Triton) et garde la plus rapide, puis capture l'exécution
dans un **CUDA Graph** (un seul lancement côté CPU pour tout le réseau). `dynamic=False` : un graphe par forme d'entrée.
"""),
    code("""
import torch._dynamo, torch._inductor.config as inductor_config
inductor_config.freezing = True
COMPILE_MODE = "max-autotune"

def compile_and_time(m, example_batch, example_single):
    torch._dynamo.reset()
    cm = torch.compile(m, mode=COMPILE_MODE, dynamic=False)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(3):                    # CUDA Graphs : enregistrement aux premières exécutions
            cm(example_batch); cm(example_single)
    sync()
    return cm, time.perf_counter() - t0

expl = torch._dynamo.explain(model_gpu)(batches_g[0])
print(f"Capture TorchDynamo : {expl.graph_count} graphe(s), {expl.graph_break_count} rupture(s)")

for name, label, half, main in [("torch_compile_fp32", "torch.compile max-autotune (FP32)", False, True),
                                ("torch_compile_fp16", "torch.compile max-autotune (FP16)", True, False)]:
    m = copy.deepcopy(model_gpu)
    bs = batches_g; ss = singles_g
    if half:
        m = m.half(); bs = [b.half() for b in batches_g]; ss = [s.half() for s in singles_g]
    cm, t_comp = compile_and_time(m, bs[0], ss[0])
    print(f"{label} : compilation {t_comp:.1f} s")

    @torch.inference_mode()
    def c_infer(x, cm=cm):
        return cm(x)

    runs = run_benchmark(label, c_infer, bs, ss, sync=sync, energy_meter=gpu_meter, idle_power_W=IDLE_W)
    logits = collect_logits(c_infer, bs, to_np)
    variants[name] = make_variant(label, runs, logits, labels, is_main=main, prep_time_s=t_comp,
                                  ref_logits=ref_logits, energy_method=gpu_meter.method, energy_measured=True,
                                  extra={"compile_mode": COMPILE_MODE, "dynamo_graphs": expl.graph_count,
                                         "graph_breaks": expl.graph_break_count})
    variants[name]["_logits"] = logits
"""),
    md("## 6. Synthèse du pipeline"),
    code("""
print_summary(variants)
plot_variants(variants, "Pipeline GPU n°2 : torch.compile / TorchScript")
save_results("gpu_torch_compile", "GPU n°2 : PyTorch → torch.compile / TorchScript → CUDA → GPU", "GPU",
             variants, INPUT_SHA, indices, labels, env_extra={"idle_power_W": IDLE_W, "compile_mode": COMPILE_MODE})
"""),
    *FOOTER,
], gpu=True)

# =====================================================================
# 05 : comparaison des 4 pipelines
# =====================================================================
ANALYSIS = open(os.path.join(ROOT, "src", "analysis.py"), encoding="utf-8").read()
FIG_NOTES = {
    "fig1_debit.png": "**Débit.** Comparer d'abord CPU et GPU (ordre de grandeur), puis les deux pipelines d'une même plate-forme. Les barres d'erreur (écart-type) indiquent si l'écart est significatif.",
    "fig2_latence.png": "**Latence.** La latence unitaire (lot de 1) mesure la réactivité : le GPU y est moins avantagé qu'en débit, car un seul échantillon n'occupe pas tout le GPU et le coût de lancement des kernels domine.",
    "fig3_precision.png": "**Précision.** Les optimisations FP32 doivent donner les mêmes prédictions que la référence ; seules les variantes FP16 peuvent en changer quelques-unes.",
    "fig4_energie.png": "**Énergie.** Côté GPU : mesure NVML. Côté CPU : estimation si RAPL est inaccessible (cas de Colab), donc à comparer avec prudence.",
    "fig5_variabilite.png": "**Stabilité.** Chaque point est une exécution. Un coefficient de variation inférieur à environ 5 % indique des mesures reproductibles.",
    "fig6_accord_predictions.png": "**Cohérence des prédictions** entre toutes les variantes, et écart numérique des logits par rapport à la référence CPU.",
    "fig7_acceleration.png": "**Apport de la couche middle level** : gain par rapport à PyTorch eager sur le même matériel.",
    "fig8_preparation.png": "**Coût de préparation** : export, compilation ou construction du moteur, à amortir sur le nombre d'inférences en production.",
}
fig_cells = []
for fname, note in FIG_NOTES.items():
    fig_cells += [md(note), code(f"from IPython.display import Image, display\ndisplay(Image('figures/{fname}'))")]

nb5 = notebook([
    md("""
# Comparaison des quatre pipelines de déploiement
Ce notebook rassemble les fichiers `results/*.json` produits par les notebooks 01 à 04, calcule les
statistiques (moyenne, écart-type, min, max, coefficient de variation), puis génère les graphiques du rapport
dans `figures/`.

**Sur Colab**, au choix : renseigner l'URL du dépôt GitHub (qui contient `results/`) ou téléverser les fichiers
`results_*.zip` téléchargés à la fin de chaque notebook. **En local**, exécuter le notebook depuis le dossier `notebooks/`
ou la racine du dépôt.
"""),
    code("""
import os, glob, zipfile
REPO_URL = ""          # ex. "https://github.com/<utilisateur>/<depot>.git"
if REPO_URL:
    !git clone -q {REPO_URL} repo
    os.chdir("repo")
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
try:
    import google.colab  # noqa
    if not REPO_URL:
        from google.colab import files
        print("Téléverser les archives results_*.zip (ou les .json/.npy) des notebooks 01 à 04")
        for name in files.upload():
            if name.endswith(".zip"):
                zipfile.ZipFile(name).extractall("results")
            else:
                os.makedirs("results", exist_ok=True); os.replace(name, os.path.join("results", name))
except ImportError:
    pass
print(sorted(glob.glob("results/*.json")))
"""),
    md("## Code d'analyse (copie de `src/analysis.py`)"),
    code(ANALYSIS),
    md("## Chargement et tableau de synthèse"),
    code("""
data = load_results("results")
for p, d in data.items():
    print(f"{p:20s} | {d['env'].get('gpu', d['env'].get('cpu_model'))} | entrées {d['input_sha256']} | "
          f"{d['date']}" + ("  [TEST HORS-LIGNE : données factices]" if d.get("smoke_test") else ""))
df = export_tables(data, "results")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
df.round(3)
"""),
    md("## Graphiques"),
    code("paths = make_all_figures(data, 'figures')"),
    *fig_cells,
    md("Les tableaux sont exportés dans `results/synthese.csv` et `results/synthese.md`, les graphiques dans `figures/`. "
       "Le rapport PDF se génère ensuite avec `python report/build_report.py`."),
])

if __name__ == "__main__":
    out = os.path.join(ROOT, "notebooks")
    os.makedirs(out, exist_ok=True)
    for fname, nb in [("01_cpu_onnx_openvino.ipynb", nb1), ("02_cpu_torchscript_torch_compile.ipynb", nb2),
                      ("03_gpu_onnx_tensorrt.ipynb", nb3), ("04_gpu_torch_compile.ipynb", nb4),
                      ("05_comparaison.ipynb", nb5)]:
        nbf.write(nb, os.path.join(out, fname))
        print("écrit", fname)
