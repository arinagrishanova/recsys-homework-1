import ast
import csv
import gzip
import random
import tarfile
from pathlib import Path

SEED = 42


def prepare(archive, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for name in ("user_ratings.gz", "item_meta.gz"):
            dest = folder / name
            if not dest.exists():
                with tar.extractfile("zen_dataset/" + name) as src, dest.open("wb") as out:
                    import shutil
                    shutil.copyfileobj(src, out)
    return folder


def load_users(folder, limit=2000):
    # The first rows are selected independently of their test labels.
    users = {}
    with gzip.open(Path(folder) / "user_ratings.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            users[row["userId"]] = (ast.literal_eval(row["trainRatings"]),
                                    ast.literal_eval(row["testRatings"]))
            if len(users) >= limit:
                break
    return users


def split_users(users):
    result = {}
    for n, (u, (train, test)) in enumerate(users.items()):
        pairs = sorted(train.items())
        random.Random(SEED + n).shuffle(pairs)
        a, b = int(len(pairs) * .6), int(len(pairs) * .85)
        result[u] = (dict(pairs[:a]), dict(pairs[a:b]), dict(pairs[b:]), test)
    return result


def load_meta(folder, ids):
    result = {}
    with gzip.open(Path(folder) / "item_meta.gz", "rt", encoding="utf8", newline="") as f:
        csv.field_size_limit(2**31 - 1)
        for row in csv.DictReader(f):
            if row["itemId"] in ids:
                result[row["itemId"]] = (row["title"] or "") + " " + (row["content"] or "")[:1200]
    return result
