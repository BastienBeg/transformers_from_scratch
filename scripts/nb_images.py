#!/usr/bin/env python3
"""Absolutise ou relativise les chemins d'images dans les notebooks.

Usage:
    python scripts/nb_images.py absolutize notebooks/notebook_transformers_pedagogique.ipynb
    python scripts/nb_images.py relativize notebooks/notebook_transformers_pedagogique.ipynb
"""
import json
import re
import sys
from pathlib import Path

# ⚠️ À ADAPTER
GITLAB_USER   = "beghinba"
GITLAB_REPO   = "tz-transformers"
GITLAB_BRANCH = "main"
NOTEBOOK_DIR  = "notebooks"
IMAGES_SUBDIR = "images"

BASE_URL = f"https://gitlab.utc.fr/{GITLAB_USER}/{GITLAB_REPO}/-/raw/{GITLAB_BRANCH}/{NOTEBOOK_DIR}/{IMAGES_SUBDIR}"

# Groupes : 1 = 'src="'  , 2 = nom du fichier  , 3 = '"'
REL_RE = re.compile(r'(src=")(?:\./)?' + re.escape(IMAGES_SUBDIR) + r'/([^"]+)(")')
ABS_RE = re.compile(r'(src=")' + re.escape(BASE_URL) + r'/([^"]+)(")')


def transform(path: Path, to_abs: bool):
    nb = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        new_lines = []
        for line in cell.get("source", []):
            if to_abs:
                new = REL_RE.sub(
                    lambda m: f'{m.group(1)}{BASE_URL}/{m.group(2)}{m.group(3)}',
                    line,
                )
            else:
                new = ABS_RE.sub(
                    lambda m: f'{m.group(1)}{IMAGES_SUBDIR}/{m.group(2)}{m.group(3)}',
                    line,
                )
            if new != line:
                changed = True
            new_lines.append(new)
        cell["source"] = new_lines
    if changed:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("absolutize", "relativize"):
        print(__doc__)
        sys.exit(2)
    mode, target = sys.argv[1], Path(sys.argv[2])
    if not target.exists():
        sys.exit(f"Fichier introuvable : {target}")
    transform(target, to_abs=(mode == "absolutize"))