"""Create the Amazon.ia standard view on /NAS as hard links. Runs on the A100.

    python3 amazonia_link.py <bundle-dir> [--dest /NAS/Amazon.ia] [--dry-run]

<bundle-dir> is out/amazonia/ copied from the Mac (manifest.tsv plus the metadata).
Every row of manifest.tsv is `src<TAB>dst`; dst is relative to --dest. The link is
created only if dst does not exist; an existing dst must already be the same inode.
Original files are never opened for writing, moved or renamed. Metadata files are
copied (they are new files, not links). Re-running is safe.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter

META = ["README.md", "summary.json", "pending.csv", "duplicates.csv", "manifest.tsv",
        "camera-traps/datapackage.json", "camera-traps/deployments.csv", "camera-traps/media.csv",
        "camera-traps/observations.csv", "acoustics/meta.xml", "acoustics/event.txt",
        "acoustics/humboldt.txt", "acoustics/multimedia.txt", "acoustics/occurrence.txt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--dest", default="/NAS/Amazon.ia")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(os.path.dirname(a.dest)):
        sys.exit(f"{os.path.dirname(a.dest)} is not mounted")

    c, errors, made_dirs = Counter(), [], set()
    with open(os.path.join(a.bundle, "manifest.tsv"), encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            src, dst = line.rstrip("\n").split("\t")
            dst = os.path.join(a.dest, dst)
            try:
                s = os.stat(src)
                if os.path.lexists(dst):
                    c["same inode" if os.stat(dst).st_ino == s.st_ino else "EXISTS, OTHER FILE"] += 1
                    continue
                if a.dry_run:
                    c["would link"] += 1
                    continue
                d = os.path.dirname(dst)
                if d not in made_dirs:
                    os.makedirs(d, exist_ok=True)
                    made_dirs.add(d)
                os.link(src, dst)
                if os.stat(dst).st_ino != s.st_ino:
                    raise OSError("link has a different inode")
                c["linked"] += 1
            except OSError as e:
                c["error"] += 1
                errors.append(f"{src}\t{dst}\t{e}")
            if n % 20000 == 0:
                print(f"{n:,} {dict(c)}", flush=True)
    if not a.dry_run:
        for m in META:
            src = os.path.join(a.bundle, m)
            if os.path.exists(src):
                os.makedirs(os.path.dirname(os.path.join(a.dest, m)), exist_ok=True)
                shutil.copyfile(src, os.path.join(a.dest, m))
        if errors:
            with open(os.path.join(a.dest, "link_errors.tsv"), "w", encoding="utf-8") as f:
                f.write("\n".join(errors) + "\n")
    print("done", dict(c))
    for e in errors[:10]:
        print(e)


if __name__ == "__main__":
    main()
