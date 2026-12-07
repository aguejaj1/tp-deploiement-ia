# Chaînes de déploiement d'un modèle d'IA : ResNet-18 sur CPU et GPU

TP de déploiement IA (EIGSI) : mise en œuvre et comparaison de **quatre pipelines d'inférence** d'un même
modèle PyTorch (ResNet-18 pré-entraîné sur ImageNet) sur 50 images du jeu de test CIFAR-10, dans Google Colab.

| # | Pipeline | Haut niveau → Format → Middle level → Bas niveau → Matériel | Notebook |
|---|---|---|---|
| CPU 1 | ONNX + OpenVINO | PyTorch → ONNX → OpenVINO Runtime → oneDNN → CPU | [`01_cpu_onnx_openvino.ipynb`](notebooks/01_cpu_onnx_openvino.ipynb) |
| CPU 2 | TorchScript / torch.compile | PyTorch → TorchScript / FX + Inductor → kernels C++ + oneDNN → CPU | [`02_cpu_torchscript_torch_compile.ipynb`](notebooks/02_cpu_torchscript_torch_compile.ipynb) |
| GPU 1 | ONNX + TensorRT | PyTorch → ONNX → TensorRT (FP32 / FP16) → CUDA / cuDNN → GPU | [`03_gpu_onnx_tensorrt.ipynb`](notebooks/03_gpu_onnx_tensorrt.ipynb) |
| GPU 2 | torch.compile / TorchScript | PyTorch → FX + Inductor (Triton, CUDA Graphs) → CUDA / cuDNN → GPU | [`04_gpu_torch_compile.ipynb`](notebooks/04_gpu_torch_compile.ipynb) |
| | Comparaison | Statistiques et graphiques des 4 pipelines | [`05_comparaison.ipynb`](notebooks/05_comparaison.ipynb) |

Chaque notebook mesure aussi **PyTorch eager** sur le même matériel, comme référence de vitesse et de prédictions.

## Objectif

Comprendre le rôle de chaque couche logicielle (format intermédiaire, runtime, compilateur, kernels) et mesurer son
impact sur :

- le **débit** (images/s) et la **latence** (par lot de 10 et par image) ;
- la **précision Top-1** et la **cohérence des prédictions** avec la référence PyTorch ;
- la **consommation énergétique** (énergie par image, puissance moyenne) ;
- la **stabilité** des mesures (moyenne, écart-type, min, max, coefficient de variation sur ≥ 3 exécutions).

## Organisation du dépôt

```
├── notebooks/            # 01–04 : un notebook par pipeline (Colab) · 05 : comparaison et graphiques
├── results/              # mesures brutes (<pipeline>.json + logits .npy), synthese.csv / synthese.md
├── figures/              # graphiques générés par 05_comparaison.ipynb
├── report/
│   ├── rapport_technique.pdf   # rapport technique
│   └── build_report.py         # génère le PDF à partir de results/ et figures/
├── src/
│   ├── tp_common.py      # bloc commun (données, prétraitement, mesures) copié dans les 4 notebooks
│   └── analysis.py       # statistiques et graphiques (utilisé par 05 et par le rapport)
└── tools/build_notebooks.py   # régénère les notebooks à partir de src/
```

## Protocole (identique pour les 4 pipelines)

- **Données** : les 5 premières images de chaque classe du jeu de test CIFAR-10 (50 images, indices enregistrés).
  Une empreinte SHA-256 des entrées prétraitées vérifie que tous les notebooks utilisent exactement les mêmes données.
- **Prétraitement** : redimensionnement bilinéaire 32×32 → 224×224, normalisation ImageNet
  (moyenne `0.485, 0.456, 0.406`, écart-type `0.229, 0.224, 0.225`).
- **10 classes** : ResNet-18 prédit 1000 classes ImageNet ; les probabilités des classes ImageNet correspondant à chaque
  classe CIFAR-10 sont additionnées (correspondance dans `src/tp_common.py`). Même post-traitement partout.
- **Mesures** : lots de 10, 10 passages de chauffe, 5 exécutions par session ; débit, latence par lot, latence
  unitaire (moyenne, p50, p95), énergie sur une fenêtre ≥ 3 s. FP32 pour les pipelines principaux, FP16 en variante (GPU).
  Sur GPU, les entrées sont déjà en mémoire GPU avant le chronométrage et chaque mesure se termine par `torch.cuda.synchronize()`.
- **Énergie** : GPU mesuré par NVML ; CPU mesuré par RAPL si accessible, sinon **estimé** (temps CPU × 10 W/vCPU),
  ce qui est le cas habituel sur Colab.

## Exécution

1. **Pipelines (Kaggle Notebooks, ou Google Colab)** : les mesures de ce dépôt ont été faites sur Kaggle.
   - Kaggle : *Create → New Notebook → File → Import Notebook*, puis dans le menu **Settings** : *Internet* activé
     (compte vérifié par téléphone) et *Accelerator* = **None** pour `01` et `02`, **GPU T4 x2** pour `03` et `04`.
     Colab : *Exécution → Modifier le type d'exécution* (CPU pour 01 et 02, GPU T4 pour 03 et 04).
   - *Run all*. Durée indicative : 5–10 min (01, 02, 03), 10–15 min (04, compilation max-autotune).
   - La dernière cellule crée `results_<session>.zip` (Kaggle : panneau *Output*, `/kaggle/working`, ⋮ → *Download* ;
     Colab : téléchargement direct) : en extraire le contenu dans `results/` du dépôt.
   - *Exécutions indépendantes* : relancer un notebook dans une nouvelle session, dans le même dossier `results/`,
     ajoute ses exécutions aux précédentes (c'est le cas du notebook 02 : 2 sessions, 10 exécutions).
2. **Comparaison** : exécuter `05_comparaison.ipynb` (en local depuis le dépôt, ou sur Colab en renseignant `REPO_URL`
   ou en téléversant les archives). Les graphiques sont écrits dans `figures/`, les tableaux dans `results/`.
3. **Rapport** :
   ```bash
   pip install reportlab pandas matplotlib tabulate scipy
   python report/build_report.py        # → report/rapport_technique.pdf (+ mise à jour du tableau ci-dessous)
   ```

Pour modifier le protocole, éditer `src/tp_common.py` puis lancer `python tools/build_notebooks.py`, ce qui régénère
les quatre notebooks avec le même bloc commun.

## Principales conclusions

<!-- RESULTS:START -->
| Pipeline | Débit (img/s) | Latence unitaire (ms) | Énergie / image (mJ) | Top-1 |
|---|---|---|---|---|
| CPU 1 · ONNX→OpenVINO | 34.0 ± 1.42 | 31.8 ± 1.09 | 576 (estimée) | 54 % |
| CPU 2 · torch.compile | 37.1 ± 2.46 | 38.7 ± 20.5 | 1 017 (estimée) | 54 % |
| GPU 1 · ONNX→TensorRT | 1 749 ± 56.3 | 2.86 ± 0.0237 | 56.6 | 54 % |
| GPU 2 · torch.compile | 605 ± 6.36 | 4.28 ± 0.0364 | 123 | 54 % |

*Moyenne ± écart-type sur 5 exécutions ou plus. Détail : `results/synthese.csv` et le rapport PDF.*
<!-- RESULTS:END -->

*Mesures sur Kaggle Notebooks (Intel Xeon 4 vCPU ; GPU Tesla T4, TensorRT 11.5, PyTorch 2.11), Colab n'ayant pas donné accès au GPU.*

- **Couche intermédiaire, sur CPU** : OpenVINO (débit ×1,26, latence unitaire ÷1,50) et torch.compile (débit ×1,51) accélèrent
  PyTorch eager **sans changer une seule prédiction** (écart des logits < 5e-5). OpenVINO obtient ce résultat en occupant
  environ 2 vCPU sur 4, d'où l'énergie estimée la plus faible sur CPU.
- **Couche intermédiaire, sur GPU** : TensorRT FP32 double le débit (1 749 contre 864 img/s, 49 nœuds ONNX fusionnés en 26 couches).
  **torch.compile FP32 est au contraire plus lent qu'eager sur la T4** (605 img/s) : le gain d'un compilateur dépend du matériel
  et doit être mesuré.
- **FP16** : le levier principal sur GPU. TensorRT FP16 atteint 6 155 img/s (×7,1 par rapport à eager) et 15 mJ par image,
  torch.compile FP16 4 671 img/s, avec 100 % des prédictions inchangées.
- **CPU ou GPU** : le meilleur pipeline GPU est environ 47 fois plus rapide que le meilleur pipeline CPU en FP32 et consomme
  environ 10 fois moins d'énergie par image, malgré une puissance de 68 W.
- **Stabilité** : CV du débit d'environ 1 % sur GPU contre 2 à 9 % sur CPU (vCPU partagés). Une exécution CPU aberrante a été
  détectée et analysée. Deux sessions indépendantes du notebook 02 donnent le même débit (37,7 et 36,5 img/s).
- **Précision** : 54 % Top-1 sur les 50 images pour toutes les variantes. Les erreurs viennent du protocole zéro-shot
  ImageNet → CIFAR-10 (15 des 23 erreurs sont prédites « chien »), pas des pipelines.
