"""Génère le rapport technique PDF (report/rapport_technique.pdf) à partir de
results/*.json et des figures. Met aussi à jour la section « Principales
conclusions » du README.

Usage (depuis la racine du dépôt) :
    pip install reportlab pandas matplotlib tabulate
    python report/build_report.py

Les commentaires chiffrés sont calculés à partir des mesures ; les explications
techniques sont rédigées. Relire et compléter avant le rendu (les blocs à
compléter sont signalés en orange)."""
import os, sys, re, datetime
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
import analysis as A
import matplotlib

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether, NextPageTemplate)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ------------------------------------------------------------------ réglages
AUTHORS = os.environ.get("TP_AUTHORS", "Abdessamad Guejaj")
SCHOOL = "EIGSI Casablanca"
COURSE = "Déploiement des modèles d'IA : TP chaînes de déploiement"
OUT = os.path.join(ROOT, "report", "rapport_technique.pdf")

# ------------------------------------------------------------------ polices (Unicode : → σ ×)
fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(fdir, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", os.path.join(fdir, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", os.path.join(fdir, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", os.path.join(fdir, "DejaVuSansMono.ttf")))
from reportlab.lib.fonts import addMapping
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-B")

INK, INK2, ACCENT, RULE = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#257de0"), colors.HexColor("#d9d9d9")
ss = getSampleStyleSheet()
S = {
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.6, leading=13.6, leftIndent=14, bulletIndent=4, textColor=INK, spaceAfter=2),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, spaceBefore=10, spaceAfter=8, textColor=INK),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=4, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.2, leading=11, textColor=INK2, alignment=TA_CENTER, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=9.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=7.6, leading=9.6, textColor=INK),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=8, leading=10.5, textColor=INK, leftIndent=10, spaceAfter=6),
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=22, leading=28, alignment=TA_CENTER, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName="DV", fontSize=12.5, leading=17, alignment=TA_CENTER, textColor=INK2),
    "todo": ParagraphStyle("todo", fontName="DV-I", fontSize=9, leading=12.5, textColor=colors.HexColor("#9a4a00"),
                           backColor=colors.HexColor("#fff3e0"), borderPadding=6, spaceBefore=4, spaceAfter=8),
    "warn": ParagraphStyle("warn", fontName="DV-B", fontSize=10, leading=14, textColor=colors.HexColor("#a01818"),
                           backColor=colors.HexColor("#fdeaea"), borderPadding=8, spaceAfter=10, alignment=TA_CENTER),
    "toc1": ParagraphStyle("toc1", fontName="DV", fontSize=10, leading=15, leftIndent=10),
    "toc2": ParagraphStyle("toc2", fontName="DV", fontSize=9, leading=13, leftIndent=26, textColor=INK2),
}

def P(t, s="body"): return Paragraph(t, S[s])
def bullets(items): return [Paragraph(t, S["bullet"], bulletText="•") for t in items]
def todo(t): return P("À compléter / vérifier : " + t, "todo")
def f(x, d=1):
    if x is None or not np.isfinite(x): return "n/d"
    return A.nfmt(x) if d is None else (f"{x:,.{d}f}".replace(",", " ") if abs(x) >= 1000 else f"{x:.{d}f}")

def table(rows, widths, header_rows=1, zebra=True, align_right_from=1):
    data = [[c if not isinstance(c, str) else Paragraph(c, S["cellb" if i < header_rows else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    st = [("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.8, INK),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(header_rows, len(rows)):
            if (i - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f6f8")))
    t.setStyle(TableStyle(st))
    return t

def figure(path, caption, width=17 * cm):
    if not os.path.exists(path):
        return [todo(f"figure {os.path.basename(path)} absente : exécuter notebooks/05_comparaison.ipynb.")]
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return [KeepTogether([Image(path, width=width, height=width * h / w), P(caption, "cap")])]

# ------------------------------------------------------------------ document
class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                         bottomMargin=2 * cm, title="Rapport technique : chaînes de déploiement IA", author=AUTHORS, **kw)
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [fr]), PageTemplate("body", [fr], onPage=self._decor)])
        self._h = 0
    def _decor(self, c, doc):
        c.saveState(); c.setFont("DV", 7.5); c.setFillColor(INK2)
        c.drawString(2 * cm, 1.2 * cm, "Chaînes de déploiement d'un modèle d'IA : ResNet-18 sur CPU et GPU")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
        c.setStrokeColor(RULE); c.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm); c.restoreState()
    def beforeDocument(self):
        self._h = 0
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ("h1", "h2"):
            lvl = 0 if fl.style.name == "h1" else 1
            key = f"h{self._h}"; self._h += 1
            self.canv.bookmarkPage(key); self.canv.addOutlineEntry(fl.getPlainText(), key, lvl)
            self.notify("TOCEntry", (lvl, fl.getPlainText(), self.page, key))

# ------------------------------------------------------------------ données
data = A.load_results("results")
HAVE = len(data) == 4
SMOKE = any(d.get("smoke_test") for d in data.values()) or any(
    "FAKE" in str(d.get("env", {}).get("gpu", "")) for d in data.values())
df = A.summary_table(data) if data else None
FIG = "figures"
GPU_NAME = (data.get("gpu_tensorrt") or data.get("gpu_torch_compile") or {}).get("env", {}).get("gpu", "GPU")
if data:
    A.make_all_figures(data, FIG)

def main_row(p):
    if df is None: return None
    r = df[(df["Pipeline"] == A.SHORT[p]) & (df["Principal"])]
    return r.iloc[0] if len(r) else None

def ref_row(p):
    if df is None: return None
    r = df[(df["Pipeline"] == A.SHORT[p]) & (df["Variante"].str.contains("eager"))]
    return r.iloc[0] if len(r) else None

def var_row(p, needle):
    if df is None: return None
    r = df[(df["Pipeline"] == A.SHORT[p]) & (df["Variante"].str.contains(needle, regex=False))]
    return r.iloc[0] if len(r) else None

def welch_p(p1, p2, key):
    """p-valeur du test t de Welch sur les exécutions (ou None)."""
    try:
        from scipy import stats
    except ImportError:
        return None
    def runs(p):
        v = data[p]["variants"]
        name = next(n for n, x in v.items() if x["is_main"])
        return [r[key] for r in v[name]["runs"] if key in r]
    a, b = runs(p1), runs(p2)
    if len(a) < 2 or len(b) < 2: return None
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)

def compare_sentence(p1, p2, key, col, unit, higher_better=True):
    r1, r2 = main_row(p1), main_row(p2)
    if r1 is None or r2 is None: return ""
    a, b = r1[col], r2[col]
    best, worst = (p1, p2) if ((a > b) == higher_better) else (p2, p1)
    ratio = max(a, b) / min(a, b)
    pv = welch_p(p1, p2, key)
    sig = ""
    if pv is not None:
        sig = (f" L'écart est statistiquement significatif (test t de Welch, p = {pv:.3g})." if pv < 0.05 else
               f" Avec la dispersion observée, cet écart n'est pas statistiquement significatif (test t de Welch, p = {pv:.2g}).")
    return (f"<b>{A.SHORT[best]}</b> l'emporte ({f(max(a,b) if higher_better else min(a,b), None)} {unit} contre "
            f"{f(min(a,b) if higher_better else max(a,b), None)} {unit}, soit un rapport de ×{ratio:.2f}).{sig}")

def speedup(p, col, inv=False):
    m, r = main_row(p), ref_row(p)
    if m is None or r is None: return np.nan
    return r[col] / m[col] if inv else m[col] / r[col]

# ------------------------------------------------------------------ contenu
story = []
# ---- couverture
story += [Spacer(1, 4.5 * cm), P("Chaînes de déploiement d'un modèle d'IA", "title"), Spacer(1, 6),
          P("Comparaison de quatre pipelines d'inférence de ResNet-18 sur CPU et GPU", "subtitle"), Spacer(1, 1.2 * cm),
          P("PyTorch → ONNX → OpenVINO · PyTorch → torch.compile (CPU)<br/>"
            "PyTorch → ONNX → TensorRT · PyTorch → torch.compile (GPU)", "subtitle"),
          Spacer(1, 3 * cm), P(f"<b>{AUTHORS}</b>", "subtitle"), P(SCHOOL, "subtitle"), P(COURSE, "subtitle"),
          Spacer(1, 6), P(datetime.date.today().strftime("%d/%m/%Y"), "subtitle")]
if not HAVE or SMOKE:
    story += [Spacer(1, 1.5 * cm), P("VERSION PROVISOIRE : " + (
        "résultats issus d'un test hors-ligne (poids aléatoires / données factices). Exécuter les notebooks sur Colab puis régénérer ce rapport."
        if SMOKE else f"résultats manquants pour {[p for p in A.PIPELINE_ORDER if p not in data]}. Exécuter les notebooks sur Colab puis régénérer ce rapport."), "warn")]
story += [NextPageTemplate("body"), PageBreak()]
toc = TableOfContents(); toc.levelStyles = [S["toc1"], S["toc2"]]
story += [Paragraph("Sommaire", ParagraphStyle("toct", parent=S["h1"])), toc, PageBreak()]

# ---- 1. introduction
story += [P("1. Introduction et objectif", "h1"),
    P("Entre un modèle entraîné dans un framework de recherche et son exécution efficace sur une machine cible, "
      "plusieurs couches logicielles interviennent : le framework de haut niveau qui décrit le modèle, un format "
      "d'échange qui fige le graphe de calcul, un <i>runtime</i> ou un compilateur (couche intermédiaire) qui optimise "
      "ce graphe pour le matériel, des bibliothèques de kernels de bas niveau, et enfin le processeur lui-même. "
      "Le choix de cette chaîne détermine en grande partie la vitesse, la consommation et la facilité de déploiement d'un modèle."),
    P("Ce TP met en œuvre et compare <b>quatre chaînes de déploiement</b> d'un même modèle, ResNet-18 pré-entraîné sur "
      "ImageNet, appliqué à 50 images du jeu de test CIFAR-10 : deux sur CPU et deux sur GPU, dans Google Colab. "
      "Pour chacune, nous mesurons le débit, la latence, la précision Top-1, la cohérence des prédictions avec la "
      "référence PyTorch et, lorsque c'est possible, l'énergie consommée, sur au moins trois exécutions répétées afin "
      "d'évaluer la stabilité des mesures.")]

# ---- 2. pipelines
story += [P("2. Architecture en couches des quatre pipelines", "h1"),
    P("Le cours décompose une chaîne de déploiement en <b>Haut niveau → Format du modèle → Middle level → Bas niveau → "
      "Matériel</b>. Le tableau 1 place chaque composant utilisé dans cette grille.")]
L = [["Couche", "CPU n°1", "CPU n°2", "GPU n°1", "GPU n°2"],
     ["Haut niveau", "PyTorch (torchvision)", "PyTorch", "PyTorch", "PyTorch"],
     ["Format du modèle", "ONNX (opset 17)", "Graphe FX (TorchDynamo) ; TorchScript", "ONNX (opset 17)", "Graphe FX (TorchDynamo) ; TorchScript"],
     ["Middle level", "OpenVINO Runtime : fusions, choix des kernels, mise en page mémoire", "Inductor : freezing, fusions, génération C++/OpenMP",
      "TensorRT : fusions, sélection de tactiques par mesure, FP32/FP16", "Inductor : fusions Triton, autotuning, CUDA Graphs"],
     ["Bas niveau", "oneDNN (AVX2/AVX-512)", "Code C++ généré + oneDNN (mkldnn)", "CUDA, cuDNN/cuBLAS, kernels TensorRT", "CUDA, cuDNN/cuBLAS, kernels Triton"],
     ["Matériel", "CPU Colab", "CPU Colab", "GPU Colab (T4)", "GPU Colab (T4)"]]
story += [table(L, [2.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm]), P("Tableau 1 : décomposition en couches des quatre pipelines.", "cap")]

story += [P("2.1 CPU n°1 : PyTorch → ONNX → OpenVINO Runtime", "h2"),
    P("Le modèle est exporté en ONNX : le graphe est tracé, la normalisation par lots (BatchNorm) est repliée dans les "
      "convolutions et les poids deviennent des constantes. OpenVINO lit ce graphe, le convertit dans sa représentation "
      "interne puis le <i>compile</i> pour le CPU : fusion des activations et des additions résiduelles dans les "
      "convolutions, choix d'une disposition mémoire par blocs adaptée aux registres vectoriels, sélection des primitives "
      "oneDNN. La précision est forcée en FP32 (sinon OpenVINO passe en BF16 sur les CPU qui le permettent) et le nombre "
      "de threads est égal au nombre de vCPU, comme pour les autres pipelines CPU."),
    P("2.2 CPU n°2 : PyTorch → TorchScript / torch.compile", "h2"),
    P("Deux mécanismes natifs de PyTorch sont étudiés. <b>TorchScript</b> (<font face='DVM'>torch.jit.trace</font> puis "
      "<font face='DVM'>freeze</font> et <font face='DVM'>optimize_for_inference</font>) fige le graphe, intègre les poids, "
      "replie BatchNorm et remplace les convolutions par des appels oneDNN. <b>torch.compile</b>, le pipeline principal, "
      "capture le code Python avec TorchDynamo (un seul graphe, aucune rupture pour ResNet-18). Inductor génère ensuite du "
      "code C++/OpenMP vectorisé pour les opérations élémentaires fusionnées et délègue les convolutions à oneDNN, avec "
      "des poids pré-empaquetés (<font face='DVM'>freezing=True</font>)."),
    P("2.3 GPU n°1 : PyTorch → ONNX → TensorRT → CUDA/cuDNN", "h2"),
    P("Le même fichier ONNX est donné au <i>builder</i> TensorRT, qui fusionne les couches (Conv+BN+ReLU, addition "
      "résiduelle), puis teste plusieurs implémentations (« tactiques ») de chaque couche directement sur le GPU et garde "
      "la plus rapide. Le résultat est un moteur sérialisé propre à ce GPU et à cette version de TensorRT. Deux moteurs "
      "sont construits : FP32, même précision que la référence, et FP16, qui exploite les Tensor Cores de la T4. Le profil "
      "d'optimisation couvre les lots de 1 à 10."),
    P("2.4 GPU n°2 : PyTorch → torch.compile / TorchScript → CUDA", "h2"),
    P("En mode <font face='DVM'>max-autotune</font>, Inductor fusionne les opérations élémentaires en kernels "
      "<b>Triton</b>, compare plusieurs implémentations des convolutions (cuDNN, Triton) et capture l'ensemble du réseau "
      "dans un <b>CUDA Graph</b>, rejoué en un seul lancement. Cela supprime le coût de lancement des quelque 60 kernels "
      "côté CPU, qui domine pour les petits lots. Une variante TorchScript et une variante FP16 sont mesurées pour comparaison.")]

# ---- 3. modèle et données
story += [P("3. Modèle, données et prétraitement", "h1"),
    P("<b>Modèle.</b> ResNet-18 (torchvision, poids <font face='DVM'>IMAGENET1K_V1</font>) : 11,7 millions de paramètres, "
      "environ 1,8 GFLOP par image en 224×224, 1000 classes de sortie. Le même modèle est utilisé dans les quatre pipelines."),
    P("<b>Données.</b> 50 images du jeu de test CIFAR-10, soit les 5 premières images (par ordre d'indice) de chacune des "
      "10 classes. La sélection est déterministe ; les indices retenus sont enregistrés dans chaque fichier de résultats, "
      "et une empreinte SHA-256 du tenseur d'entrée prétraité vérifie que les quatre notebooks reçoivent exactement les "
      "mêmes données."),
    P("<b>Prétraitement</b>, identique partout : redimensionnement bilinéaire (avec anti-crénelage) de 32×32 vers 224×224, "
      "conversion en tenseur dans [0, 1], puis normalisation avec les statistiques d'ImageNet (moyenne 0,485/0,456/0,406, "
      "écart-type 0,229/0,224/0,225) utilisées lors du pré-entraînement. Le recadrage habituel <i>Resize(256) + "
      "CenterCrop(224)</i> n'est pas appliqué : il retirerait une partie d'une image déjà minuscule."),
    P("<b>De 1000 à 10 classes.</b> ResNet-18 n'a pas été ré-entraîné sur CIFAR-10 : le sujet impose le modèle pré-entraîné "
      "sur ImageNet. Pour obtenir une prédiction parmi les 10 classes, les probabilités (softmax) des classes ImageNet "
      "correspondant à chaque classe CIFAR-10 sont additionnées et la classe CIFAR de plus forte probabilité cumulée est "
      "retenue (tableau 2). Ce post-traitement est appliqué de façon identique aux sorties des quatre pipelines : il ne "
      "biaise donc pas la comparaison.")]
M = [["Classe CIFAR-10", "Classes ImageNet regroupées (indices)", "Nb"]]
MAP = {"airplane": ("airliner, warplane, wing", 3), "automobile": ("ambulance, beach wagon, cab, convertible, jeep, limousine, minivan, Model T, pickup, racer, sports car", 11),
       "bird": ("7–24, 80–100, 127–146 (tous les oiseaux)", 59), "cat": ("tabby, tiger cat, Persian, Siamese, Egyptian cat", 5),
       "deer": ("ibex, hartebeest, impala, gazelle (pas de « cerf » dans ImageNet)", 4), "dog": ("151–268 (toutes les races de chiens)", 118),
       "frog": ("bullfrog, tree frog, tailed frog", 3), "horse": ("sorrel, horse cart", 2),
       "ship": ("aircraft carrier, canoe, catamaran, container ship, fireboat, gondola, lifeboat, liner, pirate, schooner, speedboat, submarine, trimaran, yawl", 14),
       "truck": ("fire engine, garbage truck, moving van, police van, tow truck, trailer truck", 6)}
for c, (txt, n) in MAP.items():
    M.append([c, txt, str(n)])
story += [table(M, [2.6 * cm, 13.4 * cm, 1 * cm]), P("Tableau 2 : correspondance ImageNet → CIFAR-10 utilisée pour la précision Top-1.", "cap"),
    P("Cette précision « zéro-shot » est attendue nettement en dessous de celle d'un modèle entraîné sur CIFAR-10 : les images "
      "sont agrandies 7 fois (donc floues), certaines classes ont peu d'équivalents ImageNet (cheval, cerf), et la classe "
      "<i>dog</i>, avec 118 classes ImageNet, attire mécaniquement les prédictions. L'objet du TP n'est pas la précision "
      "absolue mais sa <b>conservation</b> d'un pipeline à l'autre.")]

# ---- 4. protocole
story += [P("4. Protocole expérimental", "h1"),
    P("4.1 Environnement", "h2")]
if data:
    E = [["Notebook", "Matériel", "Logiciels", "Date"]]
    for p in A.PIPELINE_ORDER:
        if p not in data: continue
        e = data[p]["env"]
        hw = e.get("gpu") or e.get("cpu_model", "?")
        hw += f" ({e.get('cpu_count')} vCPU)" if not e.get("gpu") else f", CUDA {e.get('cuda')}, cuDNN {e.get('cudnn')}"
        sw = f"torch {e['torch']}" + "".join(f", {k} {e[k]}" for k in ["openvino", "tensorrt"] if k in e)
        E.append([A.SHORT[p], hw, sw, data[p]["date"][:16].replace("T", " ")])
    story += [table(E, [3.6 * cm, 6 * cm, 4.6 * cm, 2.8 * cm]), P("Tableau 3 : environnement d'exécution relevé par chaque notebook.", "cap")]
else:
    story += [todo("tableau d'environnement généré automatiquement après exécution des notebooks.")]
cfg = next(iter(data.values()))["config"] if data else {"batch_size": 10, "n_warmup": 10, "n_runs_per_session": 5, "energy_min_s": 3.0}
story += [P("4.2 Déroulement d'une mesure", "h2"),
    P(f"Chaque notebook charge les données et le modèle, mesure d'abord PyTorch <i>eager</i> sur le même matériel "
      f"(<b>référence</b>), prépare ensuite le pipeline (export, compilation ou construction du moteur, temps relevé) puis "
      f"le mesure dans les mêmes conditions. Après {cfg['n_warmup']} passages de chauffe non mesurés (compilation JIT, "
      f"autotuning, mise en cache), <b>{cfg['n_runs_per_session']} exécutions</b> sont enchaînées, séparées par une "
      f"collecte du ramasse-miettes et une pause de 0,5 s. Une exécution comprend :"),
    *bullets([f"<b>débit</b> : les 50 images traitées par lots de {cfg['batch_size']}, une seule synchronisation à la fin ; débit = 50 / durée ;",
              f"<b>latence par lot</b> : même passage, avec synchronisation après chaque lot de {cfg['batch_size']} ;",
              "<b>latence unitaire</b> : 50 inférences d'une image (lot de 1), dont on garde la moyenne, la médiane et le 95e centile ;",
              f"<b>énergie</b> : boucle sur le jeu complet pendant au moins {cfg['energy_min_s']:g} s (fenêtre assez longue pour les "
              "compteurs matériels), puis énergie / nombre d'images traitées et puissance moyenne."]),
    P("Le chronométrage utilise <font face='DVM'>time.perf_counter()</font>. Sur GPU, les lancements de kernels sont "
      "asynchrones : chaque mesure se termine par <font face='DVM'>torch.cuda.synchronize()</font>. Les entrées sont "
      "préparées <b>avant</b> le chronométrage, au format attendu par le runtime (tenseur PyTorch, tableau NumPy pour "
      "OpenVINO) et déjà présentes sur le périphérique : on mesure l'inférence et non le transfert hôte → GPU, de la même "
      "façon pour les deux pipelines GPU."),
    P("4.3 Mesure de l'énergie", "h2"),
    *bullets(["<b>GPU</b> : bibliothèque NVML (<font face='DVM'>pynvml</font>) ; compteur d'énergie cumulée du GPU (architectures "
              "Volta et plus récentes), ou à défaut intégration de la puissance échantillonnée toutes les 5 ms. La puissance au repos "
              "est mesurée au début du notebook, ce qui permet de donner aussi une énergie « nette » au-dessus du repos.",
              "<b>CPU</b> : les compteurs Intel RAPL sont utilisés s'ils sont lisibles. Ce n'est en général pas le cas dans une machine "
              "virtuelle Colab : l'énergie est alors <b>estimée</b> par temps CPU consommé par le processus × "
              f"{10:g} W par vCPU occupé. Cette estimation est proportionnelle au travail CPU et permet de comparer les "
              "pipelines CPU entre eux, mais sa valeur absolue est une hypothèse et ne doit pas être comparée finement au GPU."]),
    P("4.4 Conditions comparables et statistiques", "h2"),
    *bullets(["mêmes 50 images (empreinte vérifiée), même prétraitement, même taille de lot, mêmes paramètres de chauffe et de répétition ;",
              "même nombre de threads <i>demandé</i> sur CPU (= nombre de vCPU, pour PyTorch et OpenVINO) ; en mode latence, OpenVINO peut "
              "toutefois n'utiliser que les cœurs physiques (voir § 5.6) ; FP32 pour les pipelines principaux, FP16 en variante seulement ;",
              "sur GPU, <font face='DVM'>cudnn.benchmark</font> activé pour toutes les variantes PyTorch (autotuning comparable à celui de TensorRT) ;",
              "pour chaque indicateur : moyenne, écart-type (estimateur non biaisé), minimum, maximum et coefficient de variation "
              "CV = σ / moyenne ; comparaison des deux pipelines d'une même plate-forme par un test t de Welch ;",
              "<b>exécutions indépendantes</b> : les résultats peuvent être cumulés sur plusieurs sessions Colab (redémarrage du runtime) "
              "en enregistrant <font face='DVM'>results/</font> sur Google Drive ; chaque exécution garde son identifiant de session."])]

# ---- 5. résultats
story += [PageBreak(), P("5. Résultats", "h1")]
if df is not None:
    story += [P("5.1 Tableau de synthèse", "h2")]
    T = [["Pipeline / variante", "Débit (img/s)", "Latence unitaire (ms)", "Latence lot (ms)", "Énergie / image (mJ)", "Puissance (W)", "Top-1 (%)", "Accord réf. (%)"]]
    for _, r in df.iterrows():
        name = ("<b>" + r["Variante"] + "</b>") if r["Principal"] else r["Variante"]
        est = "" if r["Énergie mesurée"] in (True, None) else "*"
        T.append([f"{name}<br/><font size=6.5 color='#666666'>{r['Pipeline']}</font>",
                  f"{f(r['Débit (img/s)'], None)} ± {f(r['Débit σ'], None)}",
                  f"{f(r['Latence unitaire (ms)'], None)} ± {f(r['Latence unitaire σ'], None)}",
                  f"{f(r['Latence lot (ms)'], None)} ± {f(r['Latence lot σ'], None)}",
                  f"{f(r['Énergie/img (mJ)'], None)} ± {f(r['Énergie σ (mJ)'], None)}{est}",
                  f(r["Puissance (W)"], 1), f(r["Top-1 (%)"], 0),
                  "réf." if "eager" in r["Variante"] else f(r["Accord réf. (%)"], 0)])
    story += [table(T, [4.6 * cm, 2.1 * cm, 2.1 * cm, 2 * cm, 2.2 * cm, 1.5 * cm, 1.1 * cm, 1.4 * cm]),
              P("Tableau 4 : moyenne ± écart-type sur toutes les exécutions. En gras, les quatre pipelines étudiés ; "
                "* énergie CPU estimée (voir § 4.3).", "cap"),
              P("5.2 Dispersion : minimum et maximum", "h2")]
    T2 = [["Variante", "Débit min–max (img/s)", "CV débit (%)", "Latence unit. min–max (ms)", "p95 latence (ms)", "Préparation (s)", "n"]]
    for _, r in df.iterrows():
        T2.append([r["Variante"] + f"<br/><font size=6.5 color='#666666'>{r['Pipeline']}</font>",
                   f"{f(r['Débit min'], None)} – {f(r['Débit max'], None)}", f(r["Débit CV %"], 1),
                   f"{f(r['Latence unit. min'], None)} – {f(r['Latence unit. max'], None)}", f(r["Latence p95 (ms)"], None),
                   f(r["Préparation (s)"], 1), str(r["Exécutions (n)"])])
    story += [table(T2, [5 * cm, 3 * cm, 1.6 * cm, 3 * cm, 1.8 * cm, 1.8 * cm, 0.8 * cm]),
              P("Tableau 5 : étendue des mesures, coefficient de variation et coût de préparation hors ligne.", "cap")]
else:
    story += [todo("tableaux de résultats générés automatiquement après exécution des quatre notebooks.")]

# ---------- commentaires automatiques
c1, c2, g1, g2 = (main_row(p) for p in A.PIPELINE_ORDER)
story += [P("5.3 Débit de traitement", "h2")] + figure(f"{FIG}/fig1_debit.png", "Figure 1 : débit moyen (images/s) ; barres d'erreur = écart-type ; échelle logarithmique.")
if c1 is not None and g1 is not None:
    best_cpu = max([c1, c2], key=lambda r: r["Débit (img/s)"]); best_gpu = max([g1, g2], key=lambda r: r["Débit (img/s)"])
    story += [P(f"Sur CPU, {compare_sentence('cpu_openvino', 'cpu_torch_compile', 'throughput_img_s', 'Débit (img/s)', 'img/s')} "
                f"Sur GPU, {compare_sentence('gpu_tensorrt', 'gpu_torch_compile', 'throughput_img_s', 'Débit (img/s)', 'img/s')}"),
              P(f"Le meilleur pipeline GPU traite <b>×{best_gpu['Débit (img/s)']/best_cpu['Débit (img/s)']:.0f}</b> plus d'images par "
                f"seconde que le meilleur pipeline CPU ({f(best_gpu['Débit (img/s)'], None)} contre {f(best_cpu['Débit (img/s)'], None)} img/s). "
                "Les convolutions de ResNet-18 (≈ 1,8 GFLOP par image) se parallélisent massivement : les milliers de cœurs CUDA "
                + (f"de la {GPU_NAME} (≈ 8 TFLOPS en FP32, ≈ 65 TFLOPS en FP16 avec les Tensor Cores)" if "T4" in GPU_NAME
                   else f"du GPU {GPU_NAME} (plusieurs TFLOPS en FP32, bien davantage en FP16 avec les Tensor Cores)")
                + f" dépassent de loin les {data['cpu_openvino']['env'].get('cpu_count', 2)} vCPU de Colab, "
                "dont la puissance crête est de l'ordre de la centaine de GFLOPS.")]
story += [P("5.4 Latence", "h2")] + figure(f"{FIG}/fig2_latence.png", "Figure 2 : latence unitaire (lot de 1) et latence par lot de 10 ; moyenne ± écart-type.")
if c1 is not None and g1 is not None:
    story += [P(f"Pour une image isolée, sur CPU : {compare_sentence('cpu_openvino', 'cpu_torch_compile', 'latency_bs1_ms', 'Latence unitaire (ms)', 'ms', False)} "
                f"Sur GPU : {compare_sentence('gpu_tensorrt', 'gpu_torch_compile', 'latency_bs1_ms', 'Latence unitaire (ms)', 'ms', False)}"),
              P(f"Rapport entre latence par lot de 10 et latence unitaire : ×{c1['Latence lot (ms)']/c1['Latence unitaire (ms)']:.1f} (CPU n°1), "
                f"×{c2['Latence lot (ms)']/c2['Latence unitaire (ms)']:.1f} (CPU n°2), ×{g1['Latence lot (ms)']/g1['Latence unitaire (ms)']:.1f} (GPU n°1), "
                f"×{g2['Latence lot (ms)']/g2['Latence unitaire (ms)']:.1f} (GPU n°2). Sur CPU, le temps croît presque linéairement avec le "
                "nombre d'images, car le processeur est déjà saturé avec une seule image. Sur GPU, traiter 10 images coûte bien moins "
                "que 10 fois une image : une seule image n'occupe qu'une petite partie des multiprocesseurs, et le temps fixe "
                "(lancement des kernels, synchronisation) est amorti sur tout le lot. C'est pourquoi le regroupement en lots "
                "(<i>batching</i>) est essentiel côté serveur GPU, alors qu'il apporte peu sur CPU.")]
story += [P("5.5 Précision et cohérence des prédictions", "h2")] + figure(f"{FIG}/fig3_precision.png", "Figure 3 : précision Top-1 sur les 50 images et accord avec la référence eager du même notebook.")
story += figure(f"{FIG}/fig6_accord_predictions.png", "Figure 4 : accord deux à deux des prédictions CIFAR-10 et écart maximal des logits par rapport à la référence PyTorch eager CPU.")
if df is not None:
    fp32 = df[~df["Variante"].str.contains("FP16")]
    fp16 = df[df["Variante"].str.contains("FP16")]
    accs = sorted(set(np.round(fp32["Top-1 (%)"], 1)))
    story += [P(f"Toutes les variantes FP32 obtiennent une précision Top-1 de {', '.join(f'{a:.0f} %' for a in accs)} "
                f"avec un accord minimal de {fp32['Accord réf. (%)'].min():.0f} % avec leur référence ; l'écart maximal des logits "
                f"reste inférieur à {fp32['Écart max logits'].max():.1e}. Ces écarts infimes viennent de l'ordre des opérations en "
                "virgule flottante (sommes réordonnées, fusions, autre algorithme de convolution) et ne changent pas les décisions : "
                "<b>les optimisations FP32 ne dégradent pas les résultats</b>.")]
    if len(fp16):
        story += [P(f"En FP16, l'écart maximal des logits monte à {fp16['Écart max logits'].max():.1e} (mantisse de 10 bits au lieu de 23), "
                    f"pour un accord de {fp16['Accord réf. (%)'].min():.0f} % à {fp16['Accord réf. (%)'].max():.0f} % avec la référence "
                    f"et une précision de {', '.join(f'{a:.0f} %' for a in sorted(set(np.round(fp16['Top-1 (%)'], 1))))}. "
                    "La demi-précision suffit pour un réseau de classification comme ResNet-18 ; il faut néanmoins vérifier "
                    "l'accord avec la référence sur un échantillon plus grand avant de la retenir.")]
    story += [todo("commenter les classes les plus souvent confondues (par ex. cerf, cheval, chat) à partir des prédictions enregistrées dans les JSON.")]
story += [P("5.6 Consommation énergétique", "h2")] + figure(f"{FIG}/fig4_energie.png", "Figure 5 : énergie par image (mJ, échelle log) et puissance moyenne. Énergie CPU estimée si RAPL est indisponible.")
if c1 is not None and g1 is not None:
    cpu_e = min(c1["Énergie/img (mJ)"], c2["Énergie/img (mJ)"]); gpu_e = min(g1["Énergie/img (mJ)"], g2["Énergie/img (mJ)"])
    meas = "mesurée" if c1["Énergie mesurée"] else "estimée"
    story += [P(f"Le GPU consomme plus de puissance instantanée ({f(g1['Puissance (W)'],0)}–{f(g2['Puissance (W)'],0)} W contre "
                f"{f(c1['Puissance (W)'],0)}–{f(c2['Puissance (W)'],0)} W {meas} pour le CPU), mais il termine bien plus vite : "
                f"l'énergie par image est de {f(gpu_e, None)} mJ pour le meilleur pipeline GPU contre {f(cpu_e, None)} mJ pour le "
                f"meilleur pipeline CPU, soit environ ×{cpu_e/gpu_e:.0f}. L'énergie par image vaut puissance / débit : "
                "une optimisation qui accélère l'inférence sans augmenter la puissance réduit d'autant l'énergie consommée. "
                "Sur GPU, une part importante de la puissance correspond au repos (puissance statique, mesurée en début de "
                "notebook) ; l'énergie nette par image (tableau CSV) isole la part dynamique."),
              *([P("<b>Occupation du CPU.</b> Avec l'estimation utilisée (énergie = temps CPU × 10 W), la puissance moyenne divisée par "
                   "10 W donne le nombre moyen de vCPU occupés : " + ", ".join(
                       f"{r['Variante']} ≈ {r['Puissance (W)']/10:.1f}" for _, r in df[df["Plate-forme"] == "CPU"].iterrows())
                   + f" (sur {data['cpu_openvino']['env'].get('cpu_count')} vCPU). Un écart net signifie qu'un runtime atteint son débit "
                   "en occupant moins de cœurs : c'est typiquement le cas d'OpenVINO en mode latence, qui n'utilise que les cœurs physiques "
                   "et laisse de côté les threads matériels (hyperthreading), peu utiles pour des convolutions déjà vectorisées. "
                   "Son avantage en énergie vient alors autant de cette sobriété que de sa vitesse.")]
                if not c1["Énergie mesurée"] else []),
              P(f"Entre les deux pipelines GPU : {compare_sentence('gpu_tensorrt', 'gpu_torch_compile', 'energy_per_img_J', 'Énergie/img (mJ)', 'mJ', False)} "
                "Le pipeline le plus rapide est en général aussi le plus économe, puisque la puissance varie peu d'une variante à l'autre.")]
story += [P("5.7 Stabilité et reproductibilité", "h2")] + figure(f"{FIG}/fig5_variabilite.png", "Figure 6 : à gauche, débit de chaque exécution en écart à la moyenne ; à droite, coefficients de variation.")
if df is not None:
    main = df[df["Principal"]]
    cpu_cv = df[df["Plate-forme"] == "CPU"]["Débit CV %"].mean(); gpu_cv = df[df["Plate-forme"] == "GPU"]["Débit CV %"].mean()
    worst = df.loc[df["Débit CV %"].idxmax()]; bestv = df.loc[df["Débit CV %"].idxmin()]
    story += [P(f"Le coefficient de variation du débit vaut en moyenne {cpu_cv:.1f} % sur CPU et {gpu_cv:.1f} % sur GPU. "
                f"La mesure la plus stable est « {bestv['Variante']} » ({bestv['Débit CV %']:.1f} %), la plus dispersée "
                f"« {worst['Variante']} » ({worst['Débit CV %']:.1f} %). "
                + ("Les quatre pipelines restent sous 5 %, seuil habituellement retenu pour parler de mesures reproductibles. "
                   if (main["Débit CV %"] < 5).all() else
                   "Au moins un pipeline dépasse 5 % : les écarts entre pipelines plus petits que cette dispersion ne sont pas interprétables. ")
                + "Sur Colab, les vCPU sont partagés avec d'autres machines virtuelles de l'hôte physique (« voisins bruyants »), "
                  "et sur un CPU à 2 threads le moindre processus système (ramasse-miettes, journalisation de Jupyter) prend du "
                  "temps de calcul. Sur GPU, l'exécution est dédiée, mais la fréquence peut varier avec la température et la "
                  "limite de puissance. Le 95e centile de la latence (tableau 5) montre l'effet de ces perturbations sur la latence de queue."),
              todo("si possible, répéter les notebooks dans une nouvelle session Colab (résultats sur Drive) et commenter l'écart entre sessions : il est en général plus grand que l'écart à l'intérieur d'une session (autre machine physique, autre CPU).")]

# ---- 6. analyse
story += [PageBreak(), P("6. Analyse et discussion", "h1")]
story += figure(f"{FIG}/fig7_acceleration.png", "Figure 7 : accélération apportée par la couche intermédiaire par rapport à PyTorch eager sur le même matériel.")
if c1 is not None and g1 is not None:
    s = {p: (speedup(p, "Débit (img/s)"), speedup(p, "Latence unitaire (ms)", True)) for p in A.PIPELINE_ORDER}
    story += [P("6.1 Ce qu'apporte chaque couche", "h2"),
        P(f"Par rapport à PyTorch eager sur le même matériel, le débit est multiplié par ×{s['cpu_openvino'][0]:.2f} (OpenVINO), "
          f"×{s['cpu_torch_compile'][0]:.2f} (torch.compile CPU), ×{s['gpu_tensorrt'][0]:.2f} (TensorRT FP32) et "
          f"×{s['gpu_torch_compile'][0]:.2f} (torch.compile GPU) ; la latence unitaire est divisée par ×{s['cpu_openvino'][1]:.2f}, "
          f"×{s['cpu_torch_compile'][1]:.2f}, ×{s['gpu_tensorrt'][1]:.2f} et ×{s['gpu_torch_compile'][1]:.2f}."),
        P("<b>Sur CPU</b>, le gain reste modéré : PyTorch eager appelle déjà oneDNN pour les convolutions, qui représentent "
          "l'essentiel du calcul. Les compilateurs gagnent sur le reste : repliement de BatchNorm, fusion des ReLU et des "
          "additions dans les convolutions (moins d'allers-retours en mémoire), disposition mémoire par blocs conservée d'une "
          "couche à l'autre au lieu de conversions répétées, poids pré-empaquetés. Le gain est plus net en latence unitaire, "
          "où le surcoût de l'interpréteur Python et du <i>dispatcher</i> PyTorch, fixe pour chaque opérateur, pèse davantage."),
        P("<b>Sur GPU</b>, avec de petits lots, le facteur limitant est autant le <b>lancement des kernels</b> que le calcul : "
          "en eager, chaque couche entraîne un appel Python et un lancement CUDA d'environ 5 à 10 µs, ce qui donne une latence "
          "plancher même quand le GPU est inoccupé. TensorRT (moteur exécuté en un appel, couches fusionnées) et torch.compile "
          "en mode max-autotune (CUDA Graph rejoué en un seul lancement) suppriment ce surcoût, d'où la forte baisse de la latence "
          "unitaire. Pour le débit en lots, les deux s'appuient sur les mêmes convolutions cuDNN/cuBLAS ou équivalentes, d'où des "
          "gains plus proches. Enfin, le FP16 double la bande passante utile et active les Tensor Cores de la T4 : c'est le levier "
          "le plus important sur GPU."),
        P("6.2 ONNX + runtime spécialisé ou compilation native PyTorch ?", "h2"),
        P("Les deux approches donnent des performances du même ordre ; les différences tiennent surtout à l'usage :"),
        *bullets(["<b>ONNX + OpenVINO/TensorRT</b> : le modèle devient un artefact indépendant de Python et de PyTorch (fichier .onnx, "
                  "moteur .engine), adapté à un déploiement industriel (serveur Triton, application C++, embarqué). Contreparties : une "
                  "étape d'export qui peut échouer sur des opérateurs exotiques, un moteur TensorRT lié à un GPU et à une version précise, "
                  "et un temps de construction non négligeable.",
                  "<b>torch.compile / TorchScript</b> : aucune conversion de format et une seule ligne de code ; on reste dans "
                  "l'écosystème PyTorch, ce qui facilite le débogage et l'itération. Contreparties : un temps de compilation à chaque "
                  "démarrage du processus (minutes en max-autotune), une dépendance à Python/PyTorch en production et, pour TorchScript, "
                  "une technologie en voie de dépréciation."])]
story += figure(f"{FIG}/fig8_preparation.png", "Figure 8 : temps de préparation hors ligne de chaque variante optimisée.", width=14 * cm)
if df is not None:
    prep = df.dropna(subset=["Préparation (s)"])
    if len(prep):
        slow = prep.loc[prep["Préparation (s)"].idxmax()]; fast = prep.loc[prep["Préparation (s)"].idxmin()]
        story += [P(f"Le temps de préparation va de {f(fast['Préparation (s)'],1)} s (« {fast['Variante']} ») à "
                    f"{f(slow['Préparation (s)'],1)} s (« {slow['Variante']} »). Ce coût fixe est négligeable pour un service qui "
                    "traite des millions d'images, mais pénalisant pour un traitement ponctuel ou un démarrage à froid (fonctions "
                    "serverless, autoscaling). Un moteur TensorRT se sérialise une fois pour toutes, alors que torch.compile "
                    "recompile à chaque nouveau processus, sauf si l'on utilise son cache ou l'export AOT (AOTInductor).")]
story += [P("6.3 Synthèse des compromis", "h2")]
Q = [["Critère", "CPU n°1 OpenVINO", "CPU n°2 torch.compile", "GPU n°1 TensorRT", "GPU n°2 torch.compile"],
     ["Performance", "bonne sur CPU Intel", "proche d'OpenVINO", "maximale, surtout en FP16", "élevée (CUDA Graphs)"],
     ["Précision", "identique (FP32)", "identique (FP32)", "FP32 identique ; FP16 quasi identique", "FP32 identique ; FP16 quasi identique"],
     ["Énergie / image", "élevée (CPU)", "élevée (CPU)", "la plus faible", "faible"],
     ["Préparation", "rapide (export + compilation)", "compilation à chaque démarrage", "construction longue, moteur lié au GPU", "compilation longue à chaque démarrage"],
     ["Portabilité", "CPU/GPU/NPU Intel, sans Python", "partout où tourne PyTorch", "GPU NVIDIA seulement", "GPU NVIDIA/AMD avec PyTorch"],
     ["Facilité", "export ONNX à valider", "une ligne de code", "export + API bas niveau", "une ligne de code"]]
story += [table(Q, [2.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm]), P("Tableau 6 : synthèse qualitative ; les performances mesurées sont dans le tableau 4.", "cap")]

# ---- 7. limites
story += [P("7. Limites de l'étude", "h1"),
    *bullets(["<b>50 images</b> : la précision Top-1 a une granularité de 2 % et un intervalle de confiance large (≈ ± 13 points à 95 %) ; "
              "elle sert à vérifier la conservation des prédictions, pas à évaluer le modèle.",
              "<b>Modèle non adapté à CIFAR-10</b> : la correspondance ImageNet → CIFAR-10 et l'agrandissement 32 → 224 limitent la précision absolue.",
              "<b>Énergie CPU estimée</b> sur Colab (RAPL inaccessible) : seules les comparaisons entre pipelines CPU sont significatives.",
              "<b>Environnement partagé</b> : le CPU et le GPU attribués par Colab varient d'une session à l'autre ; comparer des notebooks "
              "exécutés dans des sessions différentes ajoute une variabilité matérielle.",
              "<b>Un seul point de fonctionnement</b> (lots de 10 et de 1) : l'avantage du GPU et de TensorRT grandit avec la taille de lot, "
              "qu'il serait intéressant de faire varier (1 à 256).",
              "La quantification INT8 (OpenVINO NNCF, TensorRT INT8), autre levier majeur, n'est pas étudiée."])]

# ---- 8. conclusion
story += [P("8. Conclusion", "h1")]
if c1 is not None and g1 is not None:
    best_all = df[df["Principal"]].sort_values("Débit (img/s)", ascending=False).iloc[0]
    story += [P(f"Les quatre chaînes de déploiement ont été mises en œuvre à partir du même modèle PyTorch et mesurées dans les mêmes "
                f"conditions. Le pipeline le plus performant en débit est <b>{best_all['Pipeline']}</b> ({f(best_all['Débit (img/s)'], None)} img/s en FP32). "
                f"Sur CPU, {compare_sentence('cpu_openvino', 'cpu_torch_compile', 'throughput_img_s', 'Débit (img/s)', 'img/s')} "
                f"Sur GPU, {compare_sentence('gpu_tensorrt', 'gpu_torch_compile', 'throughput_img_s', 'Débit (img/s)', 'img/s')}")]
story += [P("Les mesures confirment trois enseignements du cours. (1) La couche intermédiaire (runtime ou compilateur) apporte un "
            "gain réel sans changer les prédictions en FP32 : fusion d'opérateurs, choix des kernels et réduction du surcoût "
            "d'exécution. (2) Le matériel reste le premier facteur : le GPU est plus rapide d'un à deux ordres de grandeur et plus "
            "économe en énergie par image, à condition de lui fournir des lots suffisants. (3) Une mesure isolée ne suffit pas : "
            "la répétition des exécutions, l'écart-type et les tests statistiques permettent de distinguer les vraies différences "
            "du bruit d'un environnement partagé. Le choix final dépend du contexte : TensorRT FP16 pour un service d'inférence "
            "GPU à fort volume, OpenVINO pour un déploiement CPU sans Python, torch.compile pour rester dans l'écosystème PyTorch "
            "avec un effort minimal.")]

# ---- annexe
story += [P("Annexe : reproduction", "h1"),
    P("Dépôt : notebooks <font face='DVM'>01</font> à <font face='DVM'>04</font> (un par pipeline, à exécuter sur Colab), "
      "<font face='DVM'>05_comparaison</font> (graphiques), <font face='DVM'>results/</font> (mesures brutes JSON + logits), "
      "<font face='DVM'>figures/</font>, <font face='DVM'>report/build_report.py</font> (ce rapport). Le bloc commun des notebooks "
      "provient de <font face='DVM'>src/tp_common.py</font> et les notebooks sont générés par "
      "<font face='DVM'>tools/build_notebooks.py</font>, ce qui garantit un code de mesure identique dans les quatre pipelines.")]

doc = Doc(OUT)
doc.multiBuild(story)
print("Rapport :", OUT, "| provisoire" if (not HAVE or SMOKE) else "")

# ------------------------------------------------------------------ README
readme = os.path.join(ROOT, "README.md")
if os.path.exists(readme) and df is not None and HAVE:
    m = df[df["Principal"]]
    lines = ["| Pipeline | Débit (img/s) | Latence unitaire (ms) | Énergie / image (mJ) | Top-1 |", "|---|---|---|---|---|"]
    for _, r in m.iterrows():
        lines.append(f"| {r['Pipeline']} | {f(r['Débit (img/s)'], None)} ± {f(r['Débit σ'], None)} | "
                     f"{f(r['Latence unitaire (ms)'], None)} ± {f(r['Latence unitaire σ'], None)} | "
                     f"{f(r['Énergie/img (mJ)'], None)}{'' if r['Énergie mesurée'] else ' (estimée)'} | {f(r['Top-1 (%)'], 0)} % |")
    block = ("\n".join(lines) + f"\n\n*Moyenne ± écart-type sur {int(m['Exécutions (n)'].min())} exécutions ou plus. "
             "Détail : `results/synthese.csv` et le rapport PDF.*" + (" **(données de test : à régénérer)**" if SMOKE else ""))
    txt = open(readme, encoding="utf-8").read()
    txt = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", "<!-- RESULTS:START -->\n" + block + "\n<!-- RESULTS:END -->", txt, flags=re.S)
    open(readme, "w", encoding="utf-8").write(txt)
    print("README mis à jour.")
