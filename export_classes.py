"""À exécuter depuis le dossier du projet après avoir copié le dataset."""
from pathlib import Path
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True, help="Dossier contenant train/, validation/ (ou val/) et test/")
args = parser.parse_args()

train_dir = Path(args.data_dir) / "train"
if not train_dir.is_dir():
    raise SystemExit(f"Dossier introuvable : {train_dir}")
classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
if len(classes) != 4:
    raise SystemExit(f"Le notebook attend 4 classes, mais {len(classes)} dossiers ont été trouvés : {classes}")
out = Path(__file__).resolve().parent / "artifacts" / "class_names.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Classes enregistrées dans {out} : {classes}")
