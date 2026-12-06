# Vision & Finance AI — Streamlit

Application unique réunissant les deux modèles fournis dans les notebooks :
- CNN : MobileNetV3 Large pour classer plusieurs images végétales.
- LSTM : réseau PyTorch à une couche, 32 unités cachées, fenêtre de 5 rendements logarithmiques pour CVX.

## 1. Arborescence attendue

```text
streamlit_cnn_lstm_app/
├── app.py
├── requirements.txt
├── export_classes.py
└── artifacts/
    ├── vegetable_images_classificator.pth
    ├── lstm_cvx_model.pth
    └── class_names.json
```

## 2. Copier les modèles entraînés

Depuis Google Drive / Colab, copie les deux artefacts créés par les notebooks :
- `vegetable_images_classificator.pth` vers `artifacts/vegetable_images_classificator.pth`
- `lstm_cvx_model.pth` vers `artifacts/lstm_cvx_model.pth`

Le CNN est chargé comme un `state_dict` MobileNetV3 Large. Dans le notebook végétal, `final_model = model_mobilenet` : il faut donc bien exporter le poids de ce modèle, et non ceux de ResNet/EfficientNet/ConvNeXt.

Le checkpoint LSTM doit contenir `model_state_dict`, `mu`, `sigma` et `seq_length`, comme dans le notebook CVX.
Le chargement conserve le mode sécurisé `weights_only=True` de PyTorch et autorise explicitement le scalaire NumPy
utilisé par les métadonnées du checkpoint. N'utilise que des checkpoints issus d'une source de confiance.

## 3. Créer la liste exacte des classes CNN

Le notebook utilise `ImageFolder` et l'ordre des classes est `image_datasets['train'].classes` (ordre alphabétique des dossiers). Il faut conserver exactement cet ordre lors de l'inférence.

Avec le dossier original du dataset, exécuter :

```bash
python export_classes.py --data-dir "/chemin/vers/vegetable_dataset"
```

Le dossier doit contenir `train/` et les quatre sous-dossiers de classes. Le script crée `artifacts/class_names.json` dans l'ordre exact attendu par `ImageFolder`.

## 4. Installation et lancement local

Python 3.10 ou 3.11 recommandé.

```bash
python -m venv .venv
# Windows :
.venv\Scripts\activate
# macOS / Linux :
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## 5. Déploiement Streamlit Community Cloud

1. Déposer `app.py`, `requirements.txt`, `export_classes.py` et le dossier `artifacts/` dans un dépôt GitHub privé.
2. Dans Streamlit Community Cloud, créer une application depuis ce dépôt et sélectionner `app.py`.
3. Déployer.

Attention : les poids PyTorch peuvent être volumineux. Vérifier les limites de taille et les règles de stockage de la plateforme choisie. Pour des artefacts trop volumineux, les héberger dans un stockage adapté et les télécharger au démarrage de l'application.

## 6. Fonctionnalités

### CNN
- Import de plusieurs images PNG/JPG/JPEG/WEBP.
- Prétraitement conforme au notebook : redimensionnement à 256, crop central à 224, normalisation ImageNet.
- Classe prédite, confiance et probabilités par classe.
- Export CSV du récapitulatif.

### LSTM CVX
- Téléchargement de l'historique CVX depuis 2010 via Yahoo Finance (`auto_adjust=True`, colonne `Close`).
- Horizon 5 séances ou 22 séances.
- Prévision récursive des rendements log, avec `mu`, `sigma` et `seq_length` du checkpoint.
- Graphique, tableau et export CSV.

## 7. Limites méthodologiques à connaître

Le LSTM du notebook a été entraîné pour prédire un rendement à une seule séance. L'application réutilise récursivement ses sorties pour obtenir 5 ou 22 séances. Ce procédé est cohérent avec l'architecture entraînée, mais l'erreur peut s'accumuler à mesure que l'horizon augmente.

Les dates sont calculées avec le calendrier NYSE lorsque `pandas-market-calendars` est disponible. Yahoo Finance fournit les derniers cours réellement disponibles ; les prévisions ne sont pas des cours observés.

Le modèle de classification est le MobileNetV3 Large sélectionné dans le notebook. Le fichier `class_names.json` est indispensable : les indices de sortie du réseau doivent correspondre aux mêmes classes et au même ordre qu'à l'entraînement.
