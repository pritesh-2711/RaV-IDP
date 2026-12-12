"""
Smoke test: n=10 samples per dataset → quality check → v1 (OpenCV) → v2 (DocRes).
Outputs a self-contained HTML report at artifacts/smoke_test/report.html.

Run from experiment/:
    python smoke_test_datasets.py [--n 10] [--max-dim 1024]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import traceback
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

# ── RaV-IDP imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from rav_idp.components.docres_backend import (
    DocResBackendError,
    DocResConfig,
    DocResSubprocessBackend,
)
from rav_idp.components.page_restorer import restore_page
from rav_idp.components.quality_profiler import profile_image
from rav_idp.components.restoration_planner import plan_page_restoration
from rav_idp.models import (
    AcquisitionMode,
    InputKind,
    PageRecord,
    QualityAssessment,
    QualityClass,
)

# ── Constants ──────────────────────────────────────────────────────────────────
EXPERIMENT_DIR = Path(__file__).parent
DATA_RAW = EXPERIMENT_DIR / "data" / "raw"
DOCRES_REPO = EXPERIMENT_DIR / "models" / "DocRes"
DOCRES_MODEL = DOCRES_REPO / "checkpoints" / "docres.pkl"
VENV_PYTHON = EXPERIMENT_DIR.parent / ".venv" / "bin" / "python3"
OUT_DIR = EXPERIMENT_DIR / "artifacts" / "smoke_test"


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Dataset samplers                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@dataclass
class Sample:
    dataset: str
    sample_id: str       # e.g. "dibco/gt/1_gt.bmp" — display only
    image_bytes: bytes   # PNG/JPEG bytes of the raw image


def _png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    return bytes(buf) if ok else b""


def _pil_to_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _load_image_file(path: Path) -> bytes | None:
    arr = cv2.imread(str(path))
    if arr is None:
        return None
    return _png(arr)


def _parquet_image_bytes(row_value) -> bytes | None:
    if isinstance(row_value, dict) and "bytes" in row_value:
        raw = row_value["bytes"]
    elif isinstance(row_value, bytes):
        raw = row_value
    else:
        return None
    try:
        img = Image.open(BytesIO(raw)).convert("RGB")
        return _pil_to_bytes(img)
    except Exception:
        return None


def _sample_file_images(dataset_name: str, paths: list[Path], n: int) -> list[Sample]:
    step = max(1, len(paths) // n)
    chosen = paths[::step][:n]
    samples = []
    for p in chosen:
        b = _load_image_file(p)
        if b:
            samples.append(Sample(dataset_name, f"{p.parent.name}/{p.name}", b))
    return samples


def _sample_parquet(dataset_name: str, parquet_paths: list[Path], img_col: str, n: int) -> list[Sample]:
    import pandas as pd
    rows: list[tuple[str, bytes]] = []
    for pq in parquet_paths:
        df = pd.read_parquet(pq)
        if img_col not in df.columns:
            continue
        step = max(1, len(df) // max(1, n - len(rows)))
        for i, row in df.iloc[::step].iterrows():
            b = _parquet_image_bytes(row[img_col])
            if b:
                rows.append((f"{pq.name}[{i}]", b))
            if len(rows) >= n:
                break
        if len(rows) >= n:
            break
    return [Sample(dataset_name, sid, b) for sid, b in rows[:n]]


def iter_all_samples(n: int) -> Iterator[Sample]:
    """Yield up to n samples from each available dataset."""

    # ── DIBCO (extracted BMP/PNG files) ──────────────────────────────────────
    dibco_imgs = sorted(
        list((DATA_RAW / "dibco_series").rglob("*.bmp"))
        + list((DATA_RAW / "dibco_series").rglob("*.png"))
    )
    # exclude GT folders — we want degraded originals; fall back to whatever is there
    orig = [p for p in dibco_imgs if "gt" not in p.parts[-2].lower() and "GT" not in p.name]
    if not orig:
        orig = dibco_imgs  # all we have is GT — use it anyway
    yield from _sample_file_images("dibco_series", orig, n)

    # ── FUNSD (HuggingFace parquet) ───────────────────────────────────────────
    funsd_parquets = sorted((DATA_RAW / "funsd" / "data").glob("*.parquet"))
    yield from _sample_parquet("funsd", funsd_parquets, "image", n)

    # ── ScanBank (HuggingFace parquet) ───────────────────────────────────────
    scan_parquets = sorted((DATA_RAW / "scanbank" / "data").glob("*.parquet"))
    yield from _sample_parquet("scanbank", scan_parquets, "image", n)

    # ── DocVQA (HuggingFace parquet, multiple sub-datasets) ──────────────────
    docvqa_root = DATA_RAW / "docvqa"
    for subdir in sorted(docvqa_root.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("."):
            continue
        parquets = sorted(subdir.glob("*.parquet"))
        if not parquets:
            continue
        sub_samples = _sample_parquet(f"docvqa/{subdir.name}", parquets, "image", n)
        yield from sub_samples
        break  # one sub-dataset is enough for a smoke test

    # ── SmartDoc-QA (parquet) ─────────────────────────────────────────────────
    smartdoc_parquet = DATA_RAW / "smartdoc_qa" / "data.parquet"
    if smartdoc_parquet.exists():
        yield from _sample_parquet("smartdoc_qa", [smartdoc_parquet], "image", n)

    # ── UVDoc benchmark (PNG images) ─────────────────────────────────────────
    uvdoc_imgs = sorted((DATA_RAW / "uvdoc_benchmark" / "UVDoc_benchmark" / "img").glob("*.png"))
    yield from _sample_file_images("uvdoc_benchmark", uvdoc_imgs, n)

    # ── Native PDFs ───────────────────────────────────────────────────────────
    pdf_paths = sorted((DATA_RAW / "native_pdfs").glob("*.pdf"))
    import fitz
    count = 0
    for pdf_path in pdf_paths:
        if count >= n:
            break
        try:
            doc = fitz.open(str(pdf_path))
            page = doc[0]
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            b = _pil_to_bytes(img)
            yield Sample("native_pdfs", pdf_path.name, b)
            count += 1
            doc.close()
        except Exception:
            continue


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Processing                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@dataclass
class ProcessedSample:
    sample: Sample
    quality: dict                   # serialisable quality profile dict
    v1_bytes: bytes | None          # OpenCV-restored
    v2_bytes: bytes | None          # DocRes-restored
    v1_ops: list[str]               # transform names applied
    docres_task: str | None
    docres_warning: str | None      # OOM / skip reason if v2 is None


def _quality_summary(assessment: QualityAssessment) -> dict:
    p = assessment.profile
    return {
        "label": p.derived_label,
        "blur": round(p.blur, 3) if p.blur is not None else None,
        "low_contrast": round(p.low_contrast, 3) if p.low_contrast is not None else None,
        "underexposure": round(p.underexposure, 3) if p.underexposure is not None else None,
        "overexposure": round(p.overexposure, 3) if p.overexposure is not None else None,
        "uneven_illumination": round(p.uneven_illumination, 3) if p.uneven_illumination is not None else None,
        "skew": round(p.skew, 3) if p.skew is not None else None,
        "skew_angle_deg": round(p.skew_angle_degrees, 2) if p.skew_angle_degrees is not None else None,
        "text_density": round(p.text_density, 4) if p.text_density is not None else None,
        "brightness_mean": round(p.brightness_mean, 1) if p.brightness_mean is not None else None,
    }


def _make_page_record(image_bytes: bytes) -> PageRecord:
    return PageRecord(
        page_index=0,
        quality_class=QualityClass.CLEAN,
        raw_image=image_bytes,
        processed_image=image_bytes,
    )


def _try_docres(
    v1_bytes: bytes,
    plan,
    backend: DocResSubprocessBackend,
    max_dim: int,
) -> tuple[bytes | None, str | None, str | None]:
    """Try DocRes at max_dim, halve on OOM, skip after two failures."""
    current_dim = max_dim
    for attempt in range(3):
        cfg = backend.config
        backend_attempt = DocResSubprocessBackend(
            DocResConfig(
                repo_dir=cfg.repo_dir,
                python_bin=cfg.python_bin,
                model_path=cfg.model_path,
                task=cfg.task,
                mode=cfg.mode,
                max_input_dimension=current_dim,
                timeout_seconds=cfg.timeout_seconds,
            )
        )
        try:
            result = backend_attempt.restore(v1_bytes, plan)
            return result.image_bytes, result.task, None
        except DocResBackendError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda" in msg or "oom" in msg:
                if attempt < 2:
                    current_dim = current_dim // 2
                    print(f"      OOM at dim={current_dim * 2}, retrying at {current_dim}...")
                    continue
                return None, None, f"oom_skipped_after_retries:final_dim={current_dim}"
            return None, None, f"docres_error:{exc!s}"[:200]
    return None, None, "oom_retries_exhausted"


def process_sample(
    sample: Sample,
    backend: DocResSubprocessBackend,
    max_dim: int,
) -> ProcessedSample:
    # 1. Quality profile
    assessment = profile_image(
        sample.image_bytes,
        scope="page",
        page_index=0,
        input_kind=InputKind.IMAGE,
        acquisition_mode=AcquisitionMode.UNKNOWN,
        enable_orientation=True,
    )
    quality = _quality_summary(assessment)

    # 2. Build restoration plan
    page = _make_page_record(sample.image_bytes)
    page = page.model_copy(update={"quality_assessment": assessment})
    plan = plan_page_restoration(page)
    v1_ops = [op.kind.value for op in plan.operations]

    # 3. OpenCV v1 restore
    try:
        v1_bytes, _ = restore_page(sample.image_bytes, plan)
    except Exception as exc:
        v1_bytes = sample.image_bytes  # fall back to original
        v1_ops = [f"error:{exc!s}"[:80]]

    # 4. DocRes v2 (only if plan has operations)
    v2_bytes: bytes | None = None
    docres_task: str | None = None
    docres_warning: str | None = None

    if plan.operations:
        v2_bytes, docres_task, docres_warning = _try_docres(v1_bytes, plan, backend, max_dim)
    else:
        docres_warning = "skipped:no_restoration_needed"

    return ProcessedSample(
        sample=sample,
        quality=quality,
        v1_bytes=v1_bytes,
        v2_bytes=v2_bytes,
        v1_ops=v1_ops,
        docres_task=docres_task,
        docres_warning=docres_warning,
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  HTML report                                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def _b64(image_bytes: bytes | None) -> str:
    if not image_bytes:
        return ""
    return base64.b64encode(image_bytes).decode()


def _img_tag(image_bytes: bytes | None, alt: str = "") -> str:
    if not image_bytes:
        return f'<div class="missing">— {alt} unavailable —</div>'
    return f'<img src="data:image/png;base64,{_b64(image_bytes)}" alt="{alt}">'


def _quality_table(q: dict) -> str:
    rows = ""
    for k, v in q.items():
        if v is None:
            continue
        if isinstance(v, float):
            bar_pct = int(v * 100) if 0.0 <= v <= 1.0 else 0
            color = "#e74c3c" if v > 0.5 else "#f39c12" if v > 0.25 else "#27ae60"
            bar = (
                f'<div class="bar-bg"><div class="bar-fill" '
                f'style="width:{bar_pct}%;background:{color}"></div></div>'
            )
            rows += f"<tr><td>{k}</td><td>{v:.3f} {bar}</td></tr>"
        else:
            rows += f"<tr><td>{k}</td><td>{v}</td></tr>"
    return f'<table class="qtable"><tbody>{rows}</tbody></table>'


def build_html(results: list[ProcessedSample]) -> str:
    # Group by dataset
    by_ds: dict[str, list[ProcessedSample]] = {}
    for r in results:
        by_ds.setdefault(r.sample.dataset, []).append(r)

    sections = ""
    for ds, items in by_ds.items():
        cards = ""
        for r in items:
            ops_str = ", ".join(r.v1_ops) if r.v1_ops else "none"
            v2_label = f"v2 DocRes ({r.docres_task})" if r.docres_task else "v2 DocRes"
            v2_note = f'<div class="note">{r.docres_warning}</div>' if r.docres_warning else ""

            cards += f"""
<div class="card">
  <div class="card-header">{r.sample.sample_id}</div>
  <div class="triple">
    <div class="col">
      <div class="col-label">Original (v0)</div>
      {_img_tag(r.sample.image_bytes, "original")}
    </div>
    <div class="col quality-col">
      <div class="col-label">Quality Assessment</div>
      {_quality_table(r.quality)}
      <div class="ops-badge">OpenCV ops: {ops_str}</div>
    </div>
    <div class="col">
      <div class="col-label">v1 OpenCV</div>
      {_img_tag(r.v1_bytes, "v1")}
    </div>
    <div class="col">
      <div class="col-label">{v2_label}</div>
      {_img_tag(r.v2_bytes, "v2")}
      {v2_note}
    </div>
  </div>
</div>"""

        sections += f"""
<section>
  <h2>{ds} <span class="count">({len(items)} samples)</span></h2>
  {cards}
</section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>RaV-IDP Smoke Test</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #1a1a2e; color: #e0e0e0; margin: 0; padding: 24px; }}
  h1 {{ color: #a29bfe; border-bottom: 2px solid #6c5ce7; padding-bottom: 8px; }}
  h2 {{ color: #74b9ff; margin-top: 40px; }}
  .count {{ font-size: 0.75em; color: #888; }}
  .card {{ background: #16213e; border-radius: 10px; margin: 16px 0; padding: 16px; box-shadow: 0 2px 8px #0003; }}
  .card-header {{ font-size: 0.85em; color: #a29bfe; margin-bottom: 12px; word-break: break-all; }}
  .triple {{ display: grid; grid-template-columns: 1fr 1.2fr 1fr 1fr; gap: 12px; align-items: start; }}
  .col {{ display: flex; flex-direction: column; gap: 6px; }}
  .col-label {{ font-size: 0.75em; text-transform: uppercase; color: #b2bec3; letter-spacing: 0.05em; }}
  .col img {{ width: 100%; border-radius: 6px; border: 1px solid #333; }}
  .missing {{ color: #636e72; font-style: italic; font-size: 0.85em; padding: 20px 0; text-align: center; }}
  .qtable {{ width: 100%; border-collapse: collapse; font-size: 0.78em; }}
  .qtable td {{ padding: 3px 6px; border-bottom: 1px solid #2d3436; vertical-align: middle; }}
  .qtable td:first-child {{ color: #b2bec3; white-space: nowrap; }}
  .bar-bg {{ background: #2d3436; border-radius: 3px; height: 6px; margin-top: 3px; }}
  .bar-fill {{ height: 6px; border-radius: 3px; }}
  .ops-badge {{ margin-top: 8px; font-size: 0.72em; color: #fdcb6e; background: #2d3436; border-radius: 4px; padding: 4px 8px; }}
  .note {{ font-size: 0.72em; color: #fd79a8; margin-top: 4px; word-break: break-all; }}
  section {{ border-top: 1px solid #2d3436; padding-top: 8px; }}
</style>
</head>
<body>
<h1>RaV-IDP Dataset Smoke Test</h1>
<p style="color:#b2bec3">n=10 per dataset &nbsp;·&nbsp; sequential, batch=1 &nbsp;·&nbsp; columns: Original → Quality → v1 OpenCV → v2 DocRes</p>
{sections}
</body>
</html>"""


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Main                                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Samples per dataset")
    parser.add_argument("--max-dim", type=int, default=1024, help="Max DocRes input dimension")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    backend = DocResSubprocessBackend(
        DocResConfig(
            repo_dir=DOCRES_REPO,
            python_bin=str(VENV_PYTHON),
            model_path=DOCRES_MODEL,
            task="auto",
            mode="opencv_then_docres",
            max_input_dimension=args.max_dim,
            timeout_seconds=300,
        )
    )

    results: list[ProcessedSample] = []
    progress_path = OUT_DIR / "progress.json"

    # Load prior progress so re-runs skip done samples
    done_ids: set[str] = set()
    if progress_path.exists():
        try:
            prior = json.loads(progress_path.read_text())
            done_ids = {r["id"] for r in prior}
            print(f"Resuming: {len(done_ids)} samples already done.")
        except Exception:
            pass

    all_samples = list(iter_all_samples(args.n))
    print(f"Total samples to process: {len(all_samples)}")

    progress_log: list[dict] = []

    for idx, sample in enumerate(all_samples, 1):
        uid = f"{sample.dataset}::{sample.sample_id}"
        print(f"[{idx}/{len(all_samples)}] {uid}")

        if uid in done_ids:
            print("  → already done, skipping")
            continue

        try:
            result = process_sample(sample, backend, args.max_dim)
            results.append(result)

            v2_status = "ok" if result.v2_bytes else (result.docres_warning or "failed")
            print(f"  quality={result.quality['label']}  ops={result.v1_ops}  docres={v2_status}")

            # Save images to disk alongside report
            stem = f"{sample.dataset.replace('/', '_')}_{idx:03d}"
            (OUT_DIR / f"{stem}_v0.png").write_bytes(sample.image_bytes)
            if result.v1_bytes:
                (OUT_DIR / f"{stem}_v1.png").write_bytes(result.v1_bytes)
            if result.v2_bytes:
                (OUT_DIR / f"{stem}_v2.png").write_bytes(result.v2_bytes)

            progress_log.append({
                "id": uid,
                "dataset": sample.dataset,
                "quality": result.quality,
                "v1_ops": result.v1_ops,
                "docres_task": result.docres_task,
                "docres_warning": result.docres_warning,
                "v1_saved": result.v1_bytes is not None,
                "v2_saved": result.v2_bytes is not None,
            })
            progress_path.write_text(json.dumps(progress_log, indent=2))

        except Exception:
            print(f"  ERROR processing sample:")
            traceback.print_exc()
            progress_log.append({"id": uid, "dataset": sample.dataset, "error": traceback.format_exc()[-300:]})
            progress_path.write_text(json.dumps(progress_log, indent=2))

    # Build HTML report
    print("\nBuilding HTML report...")
    html = build_html(results)
    report_path = OUT_DIR / "report.html"
    report_path.write_text(html, encoding="utf-8")
    print(f"\nDone. Report: {report_path}")
    print(f"Progress log: {progress_path}")


if __name__ == "__main__":
    main()
