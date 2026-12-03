"""Download + extract the DeepCrack dataset (Liu et al., Neurocomputing 2019) into data/DeepCrack.
300 train / 237 test images (544x384) with pixel-level crack labels, ~65 MB.

    python scripts/download_deepcrack.py
If the download fails, get DeepCrack.zip manually from
https://github.com/yhlleo/DeepCrack/tree/master/dataset and run:
    python scripts/download_deepcrack.py --zip path/to/DeepCrack.zip
"""
import argparse
import os
import shutil
import urllib.request
import zipfile

URLS = [
    "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip",
    "https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip",
]
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    zp = a.zip or os.path.join(ROOT, "DeepCrack.zip")
    if not a.zip and not os.path.exists(zp):
        for u in URLS:
            try:
                print("downloading", u)
                urllib.request.urlretrieve(u, zp)
                if zipfile.is_zipfile(zp):
                    break
            except Exception as e:  # noqa
                print("  failed:", e)
        else:
            raise SystemExit("Download failed - see docstring for the manual route.")
    out = os.path.join(ROOT, "DeepCrack")
    with zipfile.ZipFile(zp) as z:
        z.extractall(out)
    # flatten if the zip contains a top-level folder
    subs = [d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))]
    if "train_img" not in subs and len(subs) == 1:
        inner = os.path.join(out, subs[0])
        for d in os.listdir(inner):
            shutil.move(os.path.join(inner, d), out)
        os.rmdir(inner)
    for d in ["train_img", "train_lab", "test_img", "test_lab"]:
        print(d, len(os.listdir(os.path.join(out, d))))
    print("ready:", out)


if __name__ == "__main__":
    main()
