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

1. **Pipelines (Google Colab)** : ouvrir chaque notebook dans Colab (*Fichier → Ouvrir un notebook → GitHub*, ou
   téléverser le fichier) et choisir le type d'exécution :
   - `01` et `02` : **CPU** ; `03` et `04` : **GPU T4** (*Exécution → Modifier le type d'exécution*) ;
   - *Exécution → Tout exécuter*. Durée indicative : 5–10 min (01, 02, 03), 10–15 min (04, compilation max-autotune).
   - La dernière cellule télécharge `results_<session>.zip` : en extraire le contenu dans `results/` du dépôt.
   - *Exécutions indépendantes* (facultatif) : monter Google Drive et définir
     `os.environ["TP_RESULTS_DIR"] = "/content/drive/MyDrive/tp_deploiement/results"` avant le bloc commun ; relancer le
     notebook dans une nouvelle session ajoute les nouvelles exécutions aux précédentes.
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
*Tableau rempli automatiquement par `report/build_report.py` après exécution des notebooks.*
<!-- RESULTS:END -->

- **Couche intermédiaire** : en FP32, OpenVINO, TensorRT et torch.compile accélèrent l'inférence par rapport à PyTorch eager
  **sans changer les prédictions** (écarts de logits de l'ordre de 1e-6 sur CPU, à cause de l'ordre des opérations en virgule flottante).
- **CPU vs GPU** : le GPU l'emporte d'un à deux ordres de grandeur en débit et consomme moins d'énergie par image, malgré
  une puissance instantanée plus élevée. Son avantage dépend de la taille des lots.
- **Latence unitaire sur GPU** : elle est surtout limitée par le coût de lancement des kernels ; TensorRT et les CUDA
  Graphs de torch.compile le suppriment.
- **FP16** (TensorRT, torch.compile) : le gain de vitesse et d'énergie le plus important sur GPU, au prix d'écarts
  numériques faibles à vérifier.
- **Stabilité** : les mesures CPU de Colab (vCPU partagés) sont plus dispersées que les mesures GPU ; d'où l'intérêt
  des répétitions et des barres d'erreur.

*(Relire et ajuster ces conclusions d'après vos propres résultats.)*
