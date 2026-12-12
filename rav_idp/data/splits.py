"""Frozen dev/test splits for RaV-IDP v2 evaluation.

Protocol
--------
- ``dev``  : anything tuned or selected (fidelity thresholds, restoration
             triggers, containment ratios, prompt choices) uses only dev.
- ``test`` : reported numbers only. Never used for tuning.

Assignment is deterministic and hash-based: a group key ``k`` goes to dev when
``sha256(f"{SEED}:{dataset}:{k}")`` falls below ``dev_fraction``. Splits are made
at the *group* level (document, PDF, DocVQA ``docId``) so that pages/questions
of one document never straddle dev and test.

Within each part, samples are ordered by the same hash (groups first, then
samples), so taking the first N of a list is a fixed pseudo-random subsample
that keeps groups together. Evaluators should therefore use
``load_split(...)[:limit]`` rather than "first N rows of the raw file".

Where a dataset ships an official split with ground truth, that split is used
as-is and recorded (FUNSD, DocLayNet). Frozen files live in
``data/splits/<dataset>.json`` and are committed; ``freeze`` refuses to
overwrite them unless ``--force`` is given.

Usage::

    python -m rav_idp.data.splits freeze                 # all local datasets
    python -m rav_idp.data.splits freeze --datasets funsd docvqa
    python -m rav_idp.data.splits verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

SEED = "rav-idp-v2"
SPLIT_FORMAT_VERSION = 1
DEFAULT_DEV_FRACTION = 0.3

_EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = _EXPERIMENT_ROOT / "data" / "raw"
SPLITS_ROOT = _EXPERIMENT_ROOT / "data" / "splits"

DOCLAYNET_CORE_ZIP = (
    "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/"
    "dax-doclaynet/1.0.0/DocLayNet_core.zip"
)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _hash_unit(dataset: str, key: str) -> float:
    digest = hashlib.sha256(f"{SEED}:{dataset}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_part(dataset: str, group_key: str, dev_fraction: float) -> str:
    """Return 'dev' or 'test' for a group key."""

    return "dev" if _hash_unit(dataset, group_key) < dev_fraction else "test"


def _ordered(dataset: str, samples: Iterable[tuple[str, str]]) -> list[str]:
    """Order (group, sample) pairs by group hash, then sample hash."""

    return [
        sample
        for _, sample in sorted(
            samples,
            key=lambda gs: (_hash_unit(dataset, gs[0]), gs[0], _hash_unit(dataset, gs[1]), gs[1]),
        )
    ]


def _partition(
    dataset: str,
    samples: list[tuple[str, str]],
    dev_fraction: float,
) -> tuple[list[str], list[str]]:
    """Hash-partition (group, sample) pairs at group level."""

    dev = [(g, s) for g, s in samples if assign_part(dataset, g, dev_fraction) == "dev"]
    test = [(g, s) for g, s in samples if assign_part(dataset, g, dev_fraction) == "test"]
    return _ordered(dataset, dev), _ordered(dataset, test)


def _stratified_groups(
    dataset: str,
    groups_by_stratum: dict[str, list[str]],
    dev_fraction: float,
) -> set[str]:
    """Pick round(dev_fraction * n) groups per stratum (lowest hash first)."""

    dev_groups: set[str] = set()
    for groups in groups_by_stratum.values():
        ranked = sorted(groups, key=lambda g: (_hash_unit(dataset, g), g))
        n_dev = max(1, round(dev_fraction * len(ranked)))
        dev_groups.update(ranked[:n_dev])
    return dev_groups


def _payload(
    dataset: str,
    *,
    source: str,
    unit: str,
    group_unit: str,
    method: str,
    dev: list[str],
    test: list[str],
    notes: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    overlap = set(dev) & set(test)
    if overlap:
        raise AssertionError(f"{dataset}: {len(overlap)} ids in both dev and test")
    payload = {
        "dataset": dataset,
        "format_version": SPLIT_FORMAT_VERSION,
        "seed": SEED,
        "created": date.today().isoformat(),
        "source": source,
        "unit": unit,
        "group_unit": group_unit,
        "method": method,
        "counts": {"dev": len(dev), "test": len(test)},
        "notes": notes or [],
    }
    if extra:
        payload.update(extra)
    payload["dev"] = dev
    payload["test"] = test
    return payload


# ---------------------------------------------------------------------------
# Per-dataset builders
# ---------------------------------------------------------------------------


def build_pubtabnet(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    """PubTabNet val, split at PMC-article level (no article in both parts)."""

    path = RAW_ROOT / "pubtabnet" / "PubTabNet_2.0.0.jsonl"
    article = re.compile(r"^(PMC\d+)_")
    samples: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            # Key order varies between rows; filter cheaply, then parse.
            if '"split": "val"' not in line:
                continue
            record = json.loads(line)
            if record.get("split") != "val":
                continue
            match = article.match(record["filename"])
            group = match.group(1) if match else record["filename"]
            samples.append((group, str(record["imgid"])))
    if not samples:
        raise RuntimeError("No PubTabNet val rows parsed; check the jsonl format.")
    dev, test = _partition("pubtabnet", samples, dev_fraction)
    articles = Counter(g for g, _ in samples)
    return _payload(
        "pubtabnet",
        source="PubTabNet_2.0.0.jsonl, official split=val (9,115 tables)",
        unit="imgid",
        group_unit="PMC article id (filename prefix)",
        method=f"hash partition of official val at article level, dev_fraction={dev_fraction}",
        dev=dev,
        test=test,
        notes=[
            "PubTabNet 2.0.0 ships ground truth only for train and val; there is no labelled test split, "
            "so the official val split is partitioned.",
            "Grouped by PMC article so tables from one paper never straddle dev and test.",
            "v1 Stage 3a/4/5 used the first 500 val rows in file order; those rows now fall in both parts.",
            "The Stage 3a evaluator's default --split=test matches no PubTabNet 2.0.0 rows.",
        ],
        extra={"num_groups": len(articles)},
    )


def build_funsd(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    import pyarrow.parquet as pq

    root = RAW_ROOT / "funsd" / "data"
    dev = [str(i) for i in pq.read_table(root / "train-00000-of-00001.parquet", columns=["id"]).column("id").to_pylist()]
    test = [str(i) for i in pq.read_table(root / "test-00000-of-00001.parquet", columns=["id"]).column("id").to_pylist()]
    # ids restart at 0 in each official split, so namespace them.
    dev_ids = _ordered("funsd", [(f"train:{i}", f"train:{i}") for i in dev])
    test_ids = _ordered("funsd", [(f"test:{i}", f"test:{i}") for i in test])
    return _payload(
        "funsd",
        source="HF nielsr/funsd parquet (official train 149 / test 50)",
        unit="<official_split>:<id>",
        group_unit="form",
        method="official splits: train -> dev, test -> test",
        dev=dev_ids,
        test=test_ids,
        notes=[
            "FUNSD row ids restart at 0 in each official split; ids are prefixed with the split name.",
            "v1 Stage 3c/4/5 used FUNSD train (now dev). Text results in v2 must be reported on test (n=50).",
        ],
    )


def build_scanbank(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    import pyarrow.parquet as pq

    root = RAW_ROOT / "scanbank" / "data"
    samples: list[tuple[str, str]] = []
    figure_pages: set[str] = set()
    for path in sorted(root.glob("train-*.parquet")):
        for row in pq.read_table(path, columns=["image_id", "objects"]).to_pylist():
            image_id = str(row["image_id"])
            samples.append((image_id, image_id))
            if row["objects"] and row["objects"].get("bbox"):
                figure_pages.add(image_id)
    official_test = [
        str(row["image_id"])
        for row in pq.read_table(root / "test-00000-of-00001.parquet", columns=["image_id"]).to_pylist()
    ]
    dev, test = _partition("scanbank", samples, dev_fraction)
    return _payload(
        "scanbank",
        source="HF WKLI22/scanbank_hf parquet, official train (10,080 pages)",
        unit="image_id",
        group_unit="page (no thesis id available)",
        method=f"hash partition of official train, dev_fraction={dev_fraction}",
        dev=dev,
        test=test,
        notes=[
            "Official ScanBank test has 102 pages but only 22 contain figures (26 figures), too few to report; "
            "it is kept separately as official_test.",
            "Pages carry no thesis/document id, so pages from one thesis can fall in both parts.",
            "v1 Stage 3b used the first 500 train pages in file order.",
        ],
        extra={
            "figure_pages": {
                "dev": sum(1 for i in dev if i in figure_pages),
                "test": sum(1 for i in test if i in figure_pages),
            },
            "official_test": official_test,
        },
    )


def build_docvqa(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    import pyarrow.parquet as pq

    root = RAW_ROOT / "docvqa" / "DocVQA"
    samples: list[tuple[str, str]] = []
    for path in sorted(root.glob("validation-*.parquet")):
        table = pq.read_table(path, columns=["questionId", "docId"])
        for qid, doc_id in zip(table.column("questionId").to_pylist(), table.column("docId").to_pylist()):
            samples.append((str(doc_id), str(qid)))
    dev, test = _partition("docvqa", samples, dev_fraction)
    doc_of = {q: d for d, q in samples}
    return _payload(
        "docvqa",
        source="HF lmms-lab/DocVQA, official validation split",
        unit="questionId",
        group_unit="docId",
        method=f"hash partition of official validation at docId level, dev_fraction={dev_fraction}",
        dev=dev,
        test=test,
        notes=[
            "Official DocVQA test answers are hidden, so the validation split is partitioned.",
            "Questions are ordered by document, so a prefix [:N] keeps documents whole.",
            "v1 Stage 6 used the first 300 validation questions in file order (85 documents).",
        ],
        extra={
            "docs": {
                "dev": len({doc_of[q] for q in dev}),
                "test": len({doc_of[q] for q in test}),
            }
        },
    )


_SMARTDOC_DOC = re.compile(r"_D(\d+)_")
_SMARTDOC_ORIG = re.compile(r"^Orig_page_(\d+)\.")


def build_smartdoc_qa(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    import pyarrow.parquet as pq

    filenames = pq.read_table(RAW_ROOT / "smartdoc_qa" / "data.parquet", columns=["filename"]).column("filename").to_pylist()
    samples: list[tuple[str, str]] = []
    for name in filenames:
        # Captures: "<phone>_<S|M>_D<n>_...", originals: "Orig_page_<n>.<ext>".
        match = _SMARTDOC_DOC.search(name) or _SMARTDOC_ORIG.match(name)
        if not match:
            raise ValueError(f"SmartDoc-QA filename without document number: {name}")
        samples.append((f"D{int(match.group(1))}", name))

    def category(doc: str) -> str:
        n = int(doc[1:])
        return "contemporary" if n <= 10 else "administrative" if n <= 20 else "receipt"

    strata: dict[str, list[str]] = {}
    for doc in sorted({g for g, _ in samples}):
        strata.setdefault(category(doc), []).append(doc)
    dev_docs = _stratified_groups("smartdoc_qa", strata, dev_fraction)
    dev = _ordered("smartdoc_qa", [(g, s) for g, s in samples if g in dev_docs])
    test = _ordered("smartdoc_qa", [(g, s) for g, s in samples if g not in dev_docs])
    return _payload(
        "smartdoc_qa",
        source="SmartDoc-QA (Nayef et al. 2015), data.parquet (4,270 captures of 30 documents, 2 phones)",
        unit="filename",
        group_unit="source document D1..D30",
        method=f"document-level split, stratified by category, round({dev_fraction} * 10) docs per category in dev",
        dev=dev,
        test=test,
        notes=[
            "Categories follow Original_documents/: D1-10 contemporary (pdf), D11-20 old administrative (tif), "
            "D21-30 receipts (jpg).",
            "Splitting by document prevents captures of the same page appearing in both parts.",
            "Orig_page_<n> (clean original of document n) is assigned with its document D<n>.",
        ],
        extra={
            "dev_documents": sorted(dev_docs, key=lambda d: int(d[1:])),
            "test_documents": sorted({g for g, _ in samples} - dev_docs, key=lambda d: int(d[1:])),
        },
    )


def build_native_pdfs(dev_fraction: float = DEFAULT_DEV_FRACTION) -> dict:
    pdfs = sorted(p.stem for p in (RAW_ROOT / "native_pdfs").glob("*.pdf"))
    # Too few PDFs for a Bernoulli hash split to hit the fraction; take an exact share.
    dev_pdfs = _stratified_groups("native_pdfs", {"all": pdfs}, dev_fraction)
    dev = _ordered("native_pdfs", [(p, p) for p in pdfs if p in dev_pdfs])
    test = _ordered("native_pdfs", [(p, p) for p in pdfs if p not in dev_pdfs])
    return _payload(
        "native_pdfs",
        source="25 arXiv PDFs used in v1 Stage 3c (data/raw/native_pdfs)",
        unit="arXiv id",
        group_unit="PDF",
        method=f"exact share by PDF: round({dev_fraction} * n) lowest-hash PDFs -> dev",
        dev=dev,
        test=test,
        notes=[
            "All 25 are ML papers; this set is expected to be replaced or extended for v2 (plan.md V1).",
        ],
    )


def build_uvdoc() -> dict:
    images = sorted(p.stem for p in (RAW_ROOT / "uvdoc_benchmark" / "UVDoc_benchmark" / "img").glob("*.png"))
    return _payload(
        "uvdoc_benchmark",
        source="UVDoc benchmark (50 warped captures)",
        unit="image stem",
        group_unit="image",
        method="evaluation-only benchmark: all samples in test",
        dev=[],
        test=_ordered("uvdoc_benchmark", [(i, i) for i in images]),
        notes=[
            "No dev part: restoration triggers are calibrated on synthetic degradations, not on UVDoc.",
        ],
    )


def build_dibco() -> dict:
    root = RAW_ROOT / "dibco_series"

    def members(archive: str) -> list[str]:
        with zipfile.ZipFile(root / archive) as zf:
            return sorted(
                Path(n).stem for n in zf.namelist() if n.lower().endswith(".bmp") and "_gt" not in n.lower()
            )

    dev = [f"2016:{s}" for s in members("DIBCO2016_dataset-original.zip")]
    test = [f"2018:{s}" for s in members("dibco2018_Dataset.zip")]
    return _payload(
        "dibco_series",
        source="DIBCO 2016 (H-DIBCO), DIBCO 2017, DIBCO 2018",
        unit="<year>:<image stem>",
        group_unit="competition year",
        method="year-level split: 2016 (+2017) -> dev, 2018 -> test",
        dev=_ordered("dibco_series", [(s, s) for s in dev]),
        test=_ordered("dibco_series", [(s, s) for s in test]),
        notes=[
            "DIBCO 2017 is not enumerated: the .7z archives are not extracted and no 7z reader is installed. "
            "Add it to dev after extraction (re-run freeze --datasets dibco_series --force).",
            "DocEnTR weights model_8_2018_base.pt are assumed to hold out 2018 (trained on earlier years); "
            "verify against the DocEnTR paper before reporting DocEnTR on this test split.",
        ],
    )


def build_doclaynet() -> dict:
    from remotezip import RemoteZip

    parts: dict[str, list[str]] = {}
    with RemoteZip(DOCLAYNET_CORE_ZIP) as archive:
        for split in ("val", "test"):
            with archive.open(f"COCO/{split}.json") as handle:
                payload = json.load(handle)
            parts[split] = [image["file_name"] for image in payload["images"]]
    return _payload(
        "doclaynet",
        source="DocLayNet core 1.0.0 COCO annotations (official val / test)",
        unit="file_name",
        group_unit="page (official splits are document-disjoint)",
        method="official splits: val -> dev, test -> test",
        dev=_ordered("doclaynet", [(f, f) for f in parts["val"]]),
        test=_ordered("doclaynet", [(f, f) for f in parts["test"]]),
        notes=[
            "v1 Stage 2 used the first 500 test images in COCO order.",
        ],
    )


BUILDERS: dict[str, Callable[[], dict]] = {
    "pubtabnet": build_pubtabnet,
    "funsd": build_funsd,
    "scanbank": build_scanbank,
    "docvqa": build_docvqa,
    "smartdoc_qa": build_smartdoc_qa,
    "native_pdfs": build_native_pdfs,
    "uvdoc_benchmark": build_uvdoc,
    "dibco_series": build_dibco,
    "doclaynet": build_doclaynet,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def split_path(dataset: str) -> Path:
    return SPLITS_ROOT / f"{dataset}.json"


def load_split_file(dataset: str) -> dict:
    path = split_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"No frozen split for {dataset!r} at {path}. Run: python -m rav_idp.data.splits freeze")
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(dataset: str, part: str, limit: int | None = None) -> list[str]:
    """Return the frozen ids of ``part`` ('dev' or 'test'), optionally the first ``limit``."""

    if part not in ("dev", "test"):
        raise ValueError(f"part must be 'dev' or 'test', got {part!r}")
    ids = load_split_file(dataset)[part]
    return ids[:limit] if limit is not None else ids


def verify_split(payload: dict) -> list[str]:
    problems: list[str] = []
    dev, test = payload["dev"], payload["test"]
    if len(set(dev)) != len(dev):
        problems.append("duplicate ids in dev")
    if len(set(test)) != len(test):
        problems.append("duplicate ids in test")
    if set(dev) & set(test):
        problems.append("dev/test overlap")
    if payload["counts"] != {"dev": len(dev), "test": len(test)}:
        problems.append("counts do not match lists")
    return problems


def freeze(datasets: list[str], force: bool = False) -> None:
    SPLITS_ROOT.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        path = split_path(name)
        if path.exists() and not force:
            print(f"[skip] {name}: {path.name} exists (use --force to rebuild)")
            continue
        try:
            payload = BUILDERS[name]()
        except FileNotFoundError as exc:
            print(f"[miss] {name}: {exc}")
            continue
        problems = verify_split(payload)
        if problems:
            raise AssertionError(f"{name}: {problems}")
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"[ok]   {name}: dev={payload['counts']['dev']} test={payload['counts']['test']}")


def _main() -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify RaV-IDP dev/test splits.")
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--datasets", nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    freeze_parser.add_argument("--force", action="store_true")
    sub.add_parser("verify")
    args = parser.parse_args()

    if args.command == "freeze":
        freeze(args.datasets, force=args.force)
        return 0

    status = 0
    for path in sorted(SPLITS_ROOT.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        problems = verify_split(payload)
        print(f"{'FAIL' if problems else 'ok  '} {path.stem}: {payload['counts']} {problems or ''}")
        status |= bool(problems)
    return status


if __name__ == "__main__":
    raise SystemExit(_main())
