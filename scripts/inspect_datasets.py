"""Extract RetailAction tar archives and inspect RetailAction + RPC datasets.

All temporary paths stay strictly on Drive D:.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"D:\.vscode\tugas\SM5\PCD\UAS")
TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

import cv2  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402
import io  # noqa: E402


def print_disk_status(tag: str) -> tuple[float, float]:
    c_free = shutil.disk_usage("C:\\").free / (1024**3)
    d_free = shutil.disk_usage("D:\\").free / (1024**3)
    print(f"[{tag}] Disk Free -> C: {c_free:.2f} GB | D: {d_free:.2f} GB", flush=True)
    return c_free, d_free


def inspect_rpc() -> dict[str, Any]:
    rpc_raw = PROJECT_ROOT / "data" / "rpc" / "raw"
    print("\n" + "=" * 72)
    print("RPC DATASET INSPECTION")
    print("=" * 72)
    files = sorted(p for p in rpc_raw.rglob("*") if p.is_file() and ".cache" not in p.parts)
    summary: dict[str, Any] = {"files": [], "splits": {}}
    split_rows: Counter[str] = Counter()
    split_objs: Counter[str] = Counter()

    for f in files:
        sz = f.stat().st_size
        rel = str(f.relative_to(rpc_raw))
        entry: dict[str, Any] = {"path": str(f), "rel": rel, "bytes": sz, "mb": round(sz / 1024**2, 2)}
        if f.suffix == ".parquet":
            pf = pq.ParquetFile(f)
            nrows = pf.metadata.num_rows
            entry["num_rows"] = nrows
            entry["num_row_groups"] = pf.metadata.num_row_groups
            split_name = f.name.split("-")[0]
            split_rows[split_name] += nrows

            # Read only objects column to count total annotations fast
            obj_tbl = pf.read(columns=["objects"])
            cat_lists = obj_tbl.column("objects").combine_chunks().field("category").to_pylist()
            counts = [len(c) if c is not None else 0 for c in cat_lists]
            total_objs = sum(counts)
            split_objs[split_name] += total_objs
            entry["total_objects"] = total_objs
            entry["objs_per_img_min"] = min(counts) if counts else 0
            entry["objs_per_img_max"] = max(counts) if counts else 0
            entry["objs_per_img_mean"] = round(total_objs / len(counts), 2) if counts else 0.0

            # Sample 3 image resolutions from first row group
            rg0 = pf.read_row_group(0, columns=["image"]).slice(0, min(3, nrows)).to_pylist()
            dims = []
            for r in rg0:
                img_bytes = r["image"]["bytes"]
                with Image.open(io.BytesIO(img_bytes)) as im:
                    dims.append(f"{im.width}x{im.height}({im.mode})")
            entry["sample_image_dims"] = dims
            print(
                f"  {rel:42s} | {entry['mb']:7.2f} MB | rows={nrows:5d} | "
                f"objs={total_objs:6d} (min={entry['objs_per_img_min']}, "
                f"mean={entry['objs_per_img_mean']}, max={entry['objs_per_img_max']}) | "
                f"dims={dims}",
                flush=True,
            )
        else:
            print(f"  {rel:42s} | {entry['mb']:7.2f} MB", flush=True)
        summary["files"].append(entry)

    for sp in sorted(split_rows):
        summary["splits"][sp] = {"rows": split_rows[sp], "total_objects": split_objs[sp]}
    print("RPC Split Totals:", dict(summary["splits"]), flush=True)
    return summary


def extract_tar_safe(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".extracted_ok"
    if marker.exists():
        print(f"Skipping extraction (marker exists): {dest_dir}", flush=True)
        return
    t0 = time.perf_counter()
    print(f"Extracting {tar_path} ({tar_path.stat().st_size / 1024**3:.2f} GB) -> {dest_dir} ...", flush=True)
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        print(f"  Archive contains {len(members):,} members", flush=True)
        # Filter safe extraction (Python 3.12+ supports filter='data')
        tf.extractall(path=dest_dir, filter="data")
    marker.write_text(f"extracted from {tar_path.name} ({len(members)} members)\n", encoding="utf-8")
    print(f"  Extracted in {time.perf_counter() - t0:.1f}s", flush=True)


def summarize_structure(obj: Any, max_list_preview: int = 2, depth: int = 0) -> Any:
    if depth > 5:
        return f"<{type(obj).__name__}>"
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out[k] = summarize_structure(v, max_list_preview=max_list_preview, depth=depth + 1)
        return out
    if isinstance(obj, list):
        n = len(obj)
        if n == 0:
            return []
        if n <= max_list_preview:
            return [summarize_structure(x, max_list_preview=max_list_preview, depth=depth + 1) for x in obj]
        first = summarize_structure(obj[0], max_list_preview=max_list_preview, depth=depth + 1)
        return [first, f"... ({n} items total)"]
    return obj


def inspect_video(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"path": str(video_path), "opened": False}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nframes_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    cap.release()
    return {
        "path": str(video_path),
        "opened": True,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "num_frames": nframes_prop,
        "fourcc": fourcc,
        "size_bytes": video_path.stat().st_size,
    }


def extract_action_labels(meta: dict[str, Any]) -> list[str]:
    """Extract all action labels from a RetailAction metadata.json dict."""
    root = meta.get("content", meta) if isinstance(meta, dict) else {}
    labels_obj = root.get("labels", {}) if isinstance(root, dict) else {}
    acts = labels_obj.get("action", []) if isinstance(labels_obj, dict) else []
    labels: list[str] = []
    if isinstance(acts, list):
        for item in acts:
            if isinstance(item, dict) and "label" in item:
                labels.append(str(item["label"]))
            elif isinstance(item, str):
                labels.append(item)
    return labels


def inspect_retailaction_split(split_name: str, split_dir: Path) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"RETAILACTION SPLIT INSPECTION: {split_name} ({split_dir})")
    print("=" * 72)

    all_files = [p for p in split_dir.rglob("*") if p.is_file() and p.name != ".extracted_ok"]
    ext_counts = Counter(p.suffix.lower() for p in all_files)
    print(f"Total files: {len(all_files):,} | Extensions: {dict(ext_counts)}", flush=True)

    # Show top-level tree preview
    top_entries = sorted(split_dir.iterdir())
    print(f"Top-level entries ({len(top_entries)}): {[p.name for p in top_entries[:10]]}", flush=True)
    if top_entries and top_entries[0].is_dir():
        sub_entries = sorted(top_entries[0].iterdir())
        print(f"  Inside {top_entries[0].name} ({len(sub_entries)}): {[p.name for p in sub_entries[:10]]}", flush=True)
        if sub_entries and sub_entries[0].is_dir():
            sub2 = sorted(sub_entries[0].iterdir())
            print(f"    Inside {sub_entries[0].name} ({len(sub2)}): {[p.name for p in sub2[:10]]}", flush=True)

    json_files = sorted(
        p for p in all_files if p.suffix.lower() == ".json" and not p.name.startswith("._")
    )
    video_files = sorted(
        p
        for p in all_files
        if p.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm"}
        and not p.name.startswith("._")
    )
    print(f"JSON files: {len(json_files):,} | Video files: {len(video_files):,}", flush=True)

    # Inspect 3 sample metadata JSONs (trying to pick diverse ones if possible)
    top_key_sets: Counter[tuple[str, ...]] = Counter()
    clip_label_counts: Counter[str] = Counter()
    action_instance_counts: Counter[str] = Counter()
    actions_per_clip_counts: Counter[int] = Counter()
    sample_metas: list[dict[str, Any]] = []
    pose_key_summary: set[str] = set()
    pose_frame_counts: list[int] = []
    seen_sample_classes: set[str] = set()

    for jf in json_files:
        with jf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            top_key_sets[tuple(sorted(data.keys()))] += 1
            labels = extract_action_labels(data)
            if not labels:
                # Explicitly check if empty actions list implies no-action
                clip_label_counts["no-action (empty/missing)"] += 1
                actions_per_clip_counts[0] += 1
                primary = "no-action (empty/missing)"
            else:
                actions_per_clip_counts[len(labels)] += 1
                for lbl in labels:
                    action_instance_counts[lbl] += 1
                if len(set(labels)) == 1:
                    primary = labels[0]
                    clip_label_counts[primary] += 1
                else:
                    primary = "+".join(sorted(set(labels)))
                    clip_label_counts[f"multi:{primary}"] += 1

            # Inspect pose keys if present
            for pk in ("poses", "pose", "keypoints", "skeleton", "tracks"):
                if pk in data:
                    pv = data[pk]
                    if isinstance(pv, dict):
                        pose_key_summary.update(f"{pk}.{k}" for k in list(pv.keys())[:20])
                    elif isinstance(pv, list):
                        pose_frame_counts.append(len(pv))
                        if pv and isinstance(pv[0], dict):
                            pose_key_summary.update(f"{pk}[0].{k}" for k in pv[0].keys())
                            # check one level deeper (e.g. persons/joints)
                            for k0, v0 in pv[0].items():
                                if isinstance(v0, list) and v0 and isinstance(v0[0], dict):
                                    pose_key_summary.update(f"{pk}[0].{k0}[0].{k1}" for k1 in v0[0].keys())
                                elif isinstance(v0, dict):
                                    pose_key_summary.update(f"{pk}[0].{k0}.{k1}" for k1 in list(v0.keys())[:20])

            # Save up to 4 diverse sample metadata structures
            if len(sample_metas) < 4 and (primary not in seen_sample_classes or len(sample_metas) < 2):
                seen_sample_classes.add(primary)
                sample_metas.append({
                    "file": str(jf),
                    "top_keys": list(data.keys()),
                    "summary": summarize_structure(data, max_list_preview=2),
                })

    print("\nTop-level JSON key schemas:", dict(top_key_sets), flush=True)
    print("Pose keys observed:", sorted(pose_key_summary), flush=True)
    if pose_frame_counts:
        print(
            f"Pose list lengths: min={min(pose_frame_counts)}, max={max(pose_frame_counts)}, "
            f"mean={sum(pose_frame_counts)/len(pose_frame_counts):.1f}",
            flush=True,
        )
    print("Clip-level class counts:", dict(clip_label_counts), flush=True)
    print("Action-instance counts:", dict(action_instance_counts), flush=True)
    print("Actions-per-clip distribution:", dict(sorted(actions_per_clip_counts.items())), flush=True)

    print("\n--- SAMPLE METADATA.JSON FILES ---", flush=True)
    for idx, sm in enumerate(sample_metas, 1):
        print(f"\n[Sample {idx}] {sm['file']}")
        print(json.dumps(sm["summary"], indent=2))

    # Inspect video properties across up to 30 videos (spread evenly) + check first 5 explicitly
    vid_stats: list[dict[str, Any]] = []
    if video_files:
        step = max(1, len(video_files) // 30)
        sampled = video_files[::step][:30]
        for vf in sampled:
            vid_stats.append(inspect_video(vf))
        res_counts = Counter((v.get("width"), v.get("height")) for v in vid_stats if v.get("opened"))
        fps_counts = Counter(v.get("fps") for v in vid_stats if v.get("opened"))
        frame_vals = [v["num_frames"] for v in vid_stats if v.get("opened")]
        fourcc_counts = Counter(v.get("fourcc") for v in vid_stats if v.get("opened"))
        print(f"\nVideo properties (sampled {len(vid_stats)} of {len(video_files)} videos):", flush=True)
        print("  Resolutions (WxH):", dict(res_counts), flush=True)
        print("  FPS:", dict(fps_counts), flush=True)
        print("  FourCC:", dict(fourcc_counts), flush=True)
        if frame_vals:
            print(
                f"  Num frames: min={min(frame_vals)}, max={max(frame_vals)}, "
                f"mean={sum(frame_vals)/len(frame_vals):.1f}",
                flush=True,
            )
        print("  First 3 video details:", json.dumps(vid_stats[:3], indent=2), flush=True)

    return {
        "total_files": len(all_files),
        "ext_counts": dict(ext_counts),
        "num_json": len(json_files),
        "num_videos": len(video_files),
        "top_key_sets": {str(k): v for k, v in top_key_sets.items()},
        "pose_keys": sorted(pose_key_summary),
        "clip_label_counts": dict(clip_label_counts),
        "action_instance_counts": dict(action_instance_counts),
        "actions_per_clip": dict(sorted(actions_per_clip_counts.items())),
        "sample_videos": vid_stats[:5],
    }


def main() -> None:
    print_disk_status("Start Inspect")
    rpc_summary = inspect_rpc()

    ra_raw = PROJECT_ROOT / "data" / "retailaction" / "raw"
    ra_ext = PROJECT_ROOT / "data" / "retailaction" / "extracted"

    print("\n" + "=" * 72)
    print("RETAILACTION RAW FILES")
    print("=" * 72)
    for f in sorted(p for p in ra_raw.rglob("*") if p.is_file() and ".cache" not in p.parts):
        sz = f.stat().st_size
        print(f"  {str(f.relative_to(ra_raw)):30s} | {sz:,} bytes ({sz/1024**2:.2f} MB)", flush=True)

    val_tar = ra_raw / "data" / "validation.tar"
    test_tar = ra_raw / "data" / "test.tar"
    if val_tar.exists():
        extract_tar_safe(val_tar, ra_ext / "validation")
    if test_tar.exists():
        extract_tar_safe(test_tar, ra_ext / "test")

    val_summary = inspect_retailaction_split("validation", ra_ext / "validation")
    test_summary = inspect_retailaction_split("test", ra_ext / "test")

    report = {
        "rpc": rpc_summary,
        "retailaction_validation": val_summary,
        "retailaction_test": test_summary,
    }
    report_path = PROJECT_ROOT / "data" / "dataset_inspection_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON summary to: {report_path}", flush=True)
    print_disk_status("End Inspect")


if __name__ == "__main__":
    main()
