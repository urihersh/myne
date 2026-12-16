from fastapi import FastAPI, UploadFile, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, Response
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timedelta, timezone
import asyncio
import ipaddress
import logging
import os
import re
import json
import uuid
import base64
import httpx
import aiofiles
import numpy as np
import cv2
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

from database import init_db, get_settings, log_activity, save_setting, get_activity_by_id, mark_activity_manually_matched, mark_activity_false_positive, mark_activity_confirmed
from face_service import FaceService, warm_up_model, get_model_status
from dedup import RecentMatches, image_dhash
from google_photos import GooglePhotosService
from routers.enrollment import router as enrollment_router, load_kids, load_kid_meta, save_kid_meta
from routers.settings import router as settings_router
from routers.dashboard import router as dashboard_router
from routers.auth import router as auth_router, is_valid_session
from routers.backup import router as backup_router
from routers.digest import router as digest_router, start_scheduler

DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).parent.parent / "data"))).resolve()
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
ORIGINALS_DIR = DATA_DIR / "originals"
BOT_API_URL = os.getenv("BOT_API_URL", "http://localhost:3001")
LOGS_DIR = DATA_DIR / "logs"
LOG_PATHS = {
    "backend": LOGS_DIR / "backend.log",
    "bot": LOGS_DIR / "bot.log",
}
_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
_GENERIC_FILENAMES = {"photo.jpg", "video.mp4", "image.jpg"}
# Photos matched in the last few minutes, to catch the same picture arriving twice
# (e.g. WhatsApp's standard + HD copies).
_recent_matches = RecentMatches()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip() or "unknown"


def _extract_first_frame(video_path: str) -> bytes | None:
    """Return JPEG bytes of the first readable frame of a video, or None."""
    try:
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
        _, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes()
    except Exception:
        return None


def _save_thumbnail(img_bytes: bytes, boxes: list[dict] | None = None, all_faces: list | None = None) -> str:
    """Resize img_bytes to a JPEG thumbnail, save to THUMBNAILS_DIR, return filename.

    `all_faces` (list of [x1,y1,x2,y2] in original-image pixel space) are drawn as thin
    gray boxes for context; `boxes` (list of {bbox, label, color}) are drawn bold with a
    label — used to show exactly which face drove a match, especially in group photos.
    """
    try:
        THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return ""
        h, w = img.shape[:2]
        max_dim = 640
        scale = max_dim / max(h, w) if max(h, w) > max_dim else 1.0
        if scale != 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        for bbox in (all_faces or []):
            x1, y1, x2, y2 = [int(v * scale) for v in bbox]
            cv2.rectangle(img, (x1, y1), (x2, y2), (170, 170, 170), 1)
        for b in (boxes or []):
            if not b.get("bbox"):
                continue
            x1, y1, x2, y2 = [int(v * scale) for v in b["bbox"]]
            color = b.get("color", (0, 200, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            label = b.get("label", "")
            if label:
                ty = max(y1 - 8, 14)
                cv2.putText(img, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        fname = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19] + f"_{uuid.uuid4().hex[:6]}.jpg"
        cv2.imwrite(str(THUMBNAILS_DIR / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return fname
    except Exception:
        return ""


def _purge_dir(directory: Path, cutoff: datetime) -> None:
    if not directory.exists():
        return
    for f in directory.iterdir():
        try:
            if f.is_file() and datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
                f.unlink()
        except Exception:
            pass


def purge_old_thumbnails(retention_hours: int = 168):
    """Delete thumbnails and originals older than retention_hours."""
    cutoff = datetime.now() - timedelta(hours=retention_hours)
    _purge_dir(THUMBNAILS_DIR, cutoff)
    _purge_dir(ORIGINALS_DIR, cutoff)


def _save_original(data: bytes, row_id: int, ext: str = ".jpg") -> None:
    """Save the original media so it can be used later by the rerun-actions endpoint."""
    try:
        (ORIGINALS_DIR / f"{row_id}{ext}").write_bytes(data)
    except Exception:
        pass


def _find_original_media_path(activity_id: int, row) -> Path | None:
    """Locate the original media file for an activity row (originals dir, falling back
    to the saved-folder copy) — shared by rerun/false-positive/confirm-match endpoints."""
    if ORIGINALS_DIR.exists():
        matches = list(ORIGINALS_DIR.glob(f"{activity_id}.*"))
        if matches:
            return matches[0]
    if row.matched_photo_path:
        p = Path(row.matched_photo_path)
        if p.exists():
            return p
    return None


_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _find_still_image_path(activity_id: int, row) -> Path | None:
    """Return a still image usable for re-running face detection (negative-example and
    confirm-match features both need this — cv2 can't detect faces directly on a video
    file). For photos, the original media IS a still image. For videos, use the analyzed
    frame saved separately by _save_analyzed_frame(); if that's missing (e.g. rows logged
    before this existed), there's no still image to re-detect on."""
    frame_path = ORIGINALS_DIR / f"{activity_id}_frame.jpg"
    if frame_path.exists():
        return frame_path
    media_path = _find_original_media_path(activity_id, row)
    if media_path is not None and media_path.suffix.lower() in _VIDEO_EXTS:
        return None
    return media_path


def _save_analyzed_frame(frame_bytes: bytes | None, row_id: int) -> None:
    """Persist the exact frame a video match was scored on, so negative-example/confirm-match
    can later re-run face detection on it (the video file itself isn't readable by cv2.imread)."""
    if frame_bytes:
        _save_original(frame_bytes, row_id, "_frame.jpg")


def _matched_bboxes_with_media(activity_id: int, row) -> tuple[Path | None, dict]:
    """Resolve (still-image path, {kid_id: bbox}) for an activity row — the shared lookup
    behind the negative-example and confirm-match flows, both of which need to turn a
    stored bbox back into a fresh face embedding."""
    if not row.matched_face_bbox:
        return None, {}
    media_path = _find_still_image_path(activity_id, row)
    if media_path is None:
        return None, {}
    try:
        bboxes = json.loads(row.matched_face_bbox)
    except Exception:
        bboxes = {}
    return media_path, bboxes


def _resolve_group(group_id: str, db_settings: dict) -> tuple[list, dict, str]:
    """Return (kid_ids, kid_names, group_name) from watch_groups config."""
    kid_ids, kid_names, group_name = [], {}, group_id
    try:
        watch_groups = json.loads(db_settings.get("watch_groups", "[]"))
        for g in watch_groups:
            if g.get("id") == group_id:
                kid_ids = g.get("kid_ids", [])
                group_name = g.get("name", group_id)
                break
        all_kids = load_kids()
        kid_names = {k["id"]: k["name"] for k in all_kids}
        if not kid_ids and db_settings.get("scan_all_groups") == "true":
            kid_ids = [k["id"] for k in all_kids]
    except Exception:
        pass
    return kid_ids, kid_names, group_name


def _resolve_kids(kid_ids: str, group_id: str, group_name: str, db_settings: dict) -> tuple[list, dict, str]:
    """Return (kid_id_list, kid_names, resolved_name).

    If kid_ids is provided without a group_id, parses the comma-separated IDs directly.
    Otherwise resolves from the watch_groups config.
    """
    if kid_ids and not group_id:
        kid_id_list = [k.strip() for k in kid_ids.split(",") if k.strip()]
        kid_names = {k["id"]: k["name"] for k in load_kids()}
        return kid_id_list, kid_names, group_name or "manual scan"
    kid_id_list, kid_names, config_name = _resolve_group(group_id, db_settings)
    return kid_id_list, kid_names, group_name or config_name


def _resolve_thresholds(kid_id_list: list, global_threshold: float) -> dict[str, float]:
    """Return {kid_id: effective_threshold}, using each kid's own override (from kids.json)
    if set, falling back to the global confidence_threshold setting otherwise."""
    kid_overrides = {k["id"]: k.get("confidence_threshold") for k in load_kids()}
    return {
        kid_id: kid_overrides.get(kid_id) if kid_overrides.get(kid_id) is not None else global_threshold
        for kid_id in kid_id_list
    }


def _enrich_matches(result: dict, kid_names: dict) -> tuple[list, float]:
    """Add kid_name to each match. Return (matched_kids, best_confidence)."""
    for m in result.get("matches", []):
        m["kid_name"] = kid_names.get(m["kid_id"], m["kid_id"])
    matched_kids = [m for m in result.get("matches", []) if m["matched"]]
    best_conf = max((m["confidence"] for m in result.get("matches", [])), default=0.0)
    return matched_kids, best_conf


def _build_match_boxes(matched_kids: list) -> list[dict]:
    """Build the {bbox, label, color} list `_save_thumbnail` needs to highlight matched faces.

    cv2.putText only supports ASCII (Hershey fonts have no Hebrew/Unicode glyphs), so the
    kid's name is only included in the on-image label when it's ASCII-safe — otherwise we
    fall back to just the confidence percentage so the label never renders as garbage.
    """
    boxes = []
    for m in matched_kids:
        if not m.get("bbox"):
            continue
        pct = f"{m['confidence'] * 100:.0f}%"
        name = m.get("kid_name", "")
        label = f"{name} {pct}" if name.isascii() else pct
        boxes.append({"bbox": m["bbox"], "label": label, "color": (0, 200, 0)})
    return boxes


def _thumbnail_annotations(matched_kids: list, result: dict, is_video: bool) -> dict:
    """Face-highlight kwargs for `_save_thumbnail`.

    Videos get no overlay: the thumbnail is a single sampled frame, so boxes tell you
    nothing about the video as a whole (and when no frame matched, the thumbnail falls
    back to frame 0 while the coordinates came from a different frame entirely). The
    bbox is still persisted on the activity row — the negative-example and confirm-match
    flows re-detect on the saved analyzed frame, not on the thumbnail.
    """
    if is_video:
        return {}
    return {"boxes": _build_match_boxes(matched_kids), "all_faces": result.get("all_faces")}


def _matched_face_bbox_json(matched_kids: list) -> str:
    """Serialize {kid_id: bbox} for the ones we have a bbox for, to persist on the activity row."""
    bboxes = {m["kid_id"]: m["bbox"] for m in matched_kids if m.get("bbox")}
    return json.dumps(bboxes) if bboxes else ""


def _build_caption(names: str, count: int, best_conf: float, is_video: bool, lang: str) -> str:
    conf = f"{best_conf * 100:.0f}%"
    if lang == "he":
        medium = "סרטון" if is_video else "תמונה"
        verb = "מופיעים" if count > 1 else "מופיע"
        return f"{names} {verb} ב{medium}! ({conf} ביטחון)"
    medium = "video" if is_video else "photo"
    verb = "are" if count > 1 else "is"
    return f"{names} {verb} in this {medium}! ({conf} confidence)"


async def _forward_media(forward_to: str, media_bytes: bytes, matched_kids: list,
                         best_conf: float, is_video: bool = False) -> tuple[bool, str | None, str]:
    """Send matched photo or video to the bot. Return (forwarded, error_msg, message_id)."""
    try:
        names = " & ".join(m["kid_name"] for m in matched_kids)
        lang = get_settings().get("language", "en")
        caption = _build_caption(names, len(matched_kids), best_conf, is_video, lang)
        endpoint = "send-video" if is_video else "send"
        payload_key = "video_b64" if is_video else "image_b64"
        # Generous timeouts: the bot waits out brief WhatsApp reconnects before sending
        timeout = 180.0 if is_video else 90.0
        async with httpx.AsyncClient(timeout=timeout) as hx:
            response = await hx.post(f"{BOT_API_URL}/{endpoint}", json={
                "to": forward_to,
                "caption": caption,
                payload_key: base64.b64encode(media_bytes).decode(),
            })
        if not response.is_success:
            try:
                err = response.json().get("error") or response.text
            except Exception:
                err = response.text
            print(f"[backend] Forward failed ({response.status_code}): {err}", flush=True)
            return False, f"bot returned {response.status_code}: {err}", ""
        return True, None, response.json().get("message_id", "")
    except Exception as e:
        return False, str(e), ""


async def save_to_google_photos(media_bytes: bytes, group_name: str, matched_kids: list, settings: dict,
                               filename: str = "") -> tuple[bool, str]:
    """Upload matched photo or video to Google Photos if configured.

    Returns: (success, productUrl) - URL is empty string if upload failed or not configured
    """
    if settings.get("google_photos_enabled") != "true":
        return False, ""
    client_id = settings.get("google_photos_client_id", "").strip()
    client_secret = settings.get("google_photos_client_secret", "").strip()
    tokens_json = settings.get("google_photos_tokens", "")
    if not (client_id and client_secret and tokens_json):
        return False, ""
    try:
        tokens = json.loads(tokens_json)
    except Exception:
        return False, ""

    svc = GooglePhotosService(
        client_id, client_secret,
        redirect_uri=f"{os.getenv('BACKEND_PUBLIC_URL', 'http://localhost:8000')}/api/settings/google-photos/callback",
        tokens=tokens,
        on_tokens_updated=lambda t: save_setting("google_photos_tokens", json.dumps(t)),
    )
    upload_filename = filename or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    organize_by = settings.get("google_photos_album_organize_by", "none")
    if organize_by == "none":
        return await svc.upload_photo(media_bytes, filename=upload_filename)
    elif organize_by == "kid":
        results = await asyncio.gather(*[
            svc.upload_photo(media_bytes, album_name=m["kid_name"], filename=upload_filename)
            for m in matched_kids
        ])
        # Return first successful URL, or empty if all failed
        for success, url in results:
            if success and url:
                return True, url
        return all(success for success, _ in results), ""
    else:
        album = settings.get("google_photos_album_name", "").strip() or group_name
        return await svc.upload_photo(media_bytes, album_name=album, filename=upload_filename)


def save_matched_photo(img_bytes: bytes, group_name: str, kid_names: list, settings: dict,
                       original_filename: str = "") -> str:
    """Save a matched photo to the configured local folder. Returns saved path or ''."""
    if settings.get("save_photos_enabled") != "true":
        return ""
    save_path = settings.get("save_photos_path", "").strip()
    if not save_path:
        return ""
    base = Path(save_path)
    if original_filename and original_filename.lower() not in _GENERIC_FILENAMES:
        filename = _safe_filename(original_filename)
    else:
        ext = Path(original_filename).suffix if original_filename else ".jpg"
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19] + (ext or ".jpg")
    try:
        if settings.get("save_photos_organize_by") == "kid":
            first_path = ""
            for name in kid_names:
                folder = base / _safe_filename(name)
                folder.mkdir(parents=True, exist_ok=True)
                dest = folder / filename
                dest.write_bytes(img_bytes)
                if not first_path:
                    first_path = str(dest)
            return first_path
        else:
            folder = base / _safe_filename(group_name)
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / filename
            dest.write_bytes(img_bytes)
            return str(dest)
    except Exception:
        return ""


# ── App setup ──────────────────────────────────────────────────────────────────

async def _thumbnail_cleanup_scheduler():
    """Hourly background task: delete thumbnails older than configured retention."""
    while True:
        await asyncio.sleep(3600)
        settings = get_settings()
        try:
            hours = int(settings.get("thumbnail_retention_hours", "168") or "168")
        except ValueError:
            hours = 168
        purge_old_thumbnails(hours)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    for subdir in ["enrolled", "embeddings", "temp", "thumbnails", "originals", "logs"]:
        (DATA_DIR / subdir).mkdir(parents=True, exist_ok=True)
    _setup_file_logging(LOG_PATHS["backend"])
    _rotate_logs()
    app.state.face_service = FaceService(str(DATA_DIR))
    asyncio.get_running_loop().run_in_executor(None, warm_up_model)
    settings = get_settings()
    try:
        retention_hours = int(settings.get("thumbnail_retention_hours", "168") or "168")
    except ValueError:
        retention_hours = 168
    purge_old_thumbnails(retention_hours)
    cleanup_task = asyncio.create_task(_thumbnail_cleanup_scheduler())
    start_scheduler()
    yield
    cleanup_task.cancel()


app = FastAPI(title="Myne", lifespan=lifespan)


@app.middleware("http")
async def no_cache_middleware(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.endswith((".html", ".js")) or path in ("/", "/onboarding", "/settings"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/") or path.startswith("/api/auth/"):
        return await call_next(request)
    s = get_settings()
    if s.get("pin_enabled") != "true":
        return await call_next(request)
    client_host = request.client.host if request.client else ""
    try:
        is_internal = ipaddress.ip_address(client_host).is_private
    except ValueError:
        is_internal = client_host in ("localhost",)
    if is_internal:
        return await call_next(request)
    token = request.cookies.get("myne_session", "")
    if is_valid_session(token):
        return await call_next(request)
    return JSONResponse({"detail": "Unauthorized"}, status_code=401)


app.include_router(enrollment_router, prefix="/api/enrollment")
app.include_router(settings_router, prefix="/api/settings")
app.include_router(dashboard_router, prefix="/api/dashboard")
app.include_router(auth_router, prefix="/api/auth")
app.include_router(backup_router, prefix="/api/myne")
app.include_router(digest_router, prefix="/api/digest")

app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")


@app.get("/api/activity/thumbnail/{filename}")
async def get_activity_thumbnail(filename: str):
    if not re.match(r'^[a-zA-Z0-9_.-]+$', filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = THUMBNAILS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/activity/{activity_id}/face-crop")
async def get_activity_face_crop(activity_id: int, request: Request, kid_id: str = ""):
    """Crop the matched face out of the original image for a given kid — used to preview
    exactly which face is being excluded when marking a false positive."""
    row = get_activity_by_id(activity_id)
    if not row:
        raise HTTPException(status_code=404, detail="Activity row not found")
    media_path, bboxes = _matched_bboxes_with_media(activity_id, row)
    if media_path is None:
        raise HTTPException(status_code=404, detail="No still image available for this activity")
    bbox = bboxes.get(kid_id) or (next(iter(bboxes.values())) if bboxes else None)
    if not bbox:
        raise HTTPException(status_code=404, detail="No bbox found for this kid")
    face_service = request.app.state.face_service
    crop_b64 = face_service.get_face_crop_b64_at_bbox(str(media_path), bbox)
    if not crop_b64:
        raise HTTPException(status_code=404, detail="Could not crop face")
    return Response(content=base64.b64decode(crop_b64), media_type="image/jpeg")


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/api/model-status")
async def model_status_endpoint():
    return get_model_status()


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(str(Path(__file__).parent / "static" / "favicon.svg"), media_type="image/svg+xml")


@app.get("/")
async def root():
    return FileResponse(str(Path(__file__).parent / "static" / "myne.html"))


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/api/analyze")
async def analyze_photo(request: Request, file: UploadFile,
                        group_id: str = "", group_name: str = "", sender: str = "unknown",
                        kid_ids: str = "", forward: bool = False, skip_logging: bool = False,
                        force_actions: bool = False):
    """Called by the WhatsApp bot (or test panel) when a photo arrives."""
    file_bytes = await file.read()
    temp_path = DATA_DIR / "temp" / f"{uuid.uuid4()}.jpg"
    try:
        async with aiofiles.open(temp_path, "wb") as f:
            await f.write(file_bytes)

        db_settings = get_settings()
        global_threshold = float(db_settings.get("confidence_threshold", "0.35"))
        kid_id_list, kid_names, group_name = _resolve_kids(kid_ids, group_id, group_name, db_settings)

        if not kid_id_list:
            return {"matched": False, "faces_detected": 0, "matches": [],
                    "error": "No kids configured for this group"}

        thresholds = _resolve_thresholds(kid_id_list, global_threshold)
        face_service = request.app.state.face_service
        result = await asyncio.get_running_loop().run_in_executor(
            None, face_service.analyze_photo, str(temp_path), kid_id_list, thresholds
        )
        matched_kids, best_confidence = _enrich_matches(result, kid_names)

        # The same picture can arrive twice (e.g. standard + HD copy): act on the first match
        # only — no second forward, save, or activity row.
        photo_hash = None
        if result.get("matched") and not force_actions and not skip_logging:
            photo_hash = image_dhash(file_bytes)
            age = _recent_matches.check_and_add(photo_hash) if photo_hash is not None else None
            if age is not None:
                print(f"[backend] Skipping duplicate photo from {sender} in {group_name}: "
                      f"near-identical to one matched {age:.0f}s ago", flush=True)
                return {**result, "matched": False, "duplicate": True, "forwarded": False,
                        "saved_to_folder": False, "saved_to_gp": False}

        if force_actions:
            result["matched"] = True
            if not matched_kids:
                matched_kids = [{"kid_id": k, "kid_name": kid_names.get(k, k)} for k in kid_id_list]
            forward = True

        matched_photo_path = ""
        thumbnail_filename = ""
        google_photos_url = ""
        whatsapp_message_id = ""
        if db_settings.get("thumbnails_enabled", "true") != "false":
            thumbnail_filename = _save_thumbnail(
                file_bytes, **_thumbnail_annotations(matched_kids, result, is_video=False)
            )
        gp_saved = False
        if result.get("matched"):
            matched_photo_path = save_matched_photo(
                file_bytes, group_name, [m["kid_name"] for m in matched_kids], db_settings,
                original_filename=file.filename or ""
            )
            gp_saved, google_photos_url = await save_to_google_photos(file_bytes, group_name, matched_kids, db_settings)
            if not matched_photo_path and db_settings.get("save_photos_enabled") == "true":
                print("[backend] Local folder save failed or path not set", flush=True)
            if not gp_saved and db_settings.get("google_photos_enabled") == "true":
                print("[backend] Google Photos upload failed", flush=True)

        forwarded = False
        if result.get("matched"):
            forward_to = db_settings.get("forward_to_id")
            if forward and forward_to:
                forwarded, fwd_err, whatsapp_message_id = await _forward_media(
                    forward_to, file_bytes, matched_kids, best_confidence
                )
                if fwd_err:
                    result["forward_error"] = fwd_err
                    if photo_hash is not None:
                        _recent_matches.forget(photo_hash)  # let a later copy try again

        result["forwarded"] = forwarded
        result["saved_to_folder"] = bool(matched_photo_path)
        result["saved_to_gp"] = gp_saved
        row_id = 0
        if not skip_logging:
            row_id = log_activity(
                photo_filename=file.filename or "photo.jpg",
                sender=sender or "unknown",
                group_name=group_name or group_id or "unknown",
                faces_detected=result.get("faces_detected", 0),
                matched=result.get("matched", False),
                confidence=best_confidence,
                forwarded=forwarded,
                saved_to_gp=gp_saved,
                kid_names=", ".join(m["kid_name"] for m in matched_kids),
                matched_photo_path=matched_photo_path,
                thumbnail_filename=thumbnail_filename,
                manually_matched=force_actions,
                whatsapp_message_id=whatsapp_message_id,
                google_photos_url=google_photos_url,
                matched_face_bbox=_matched_face_bbox_json(matched_kids),
            )
            _save_original(file_bytes, row_id)

        return result
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/analyze-video")
async def analyze_video(request: Request, file: UploadFile,
                        group_id: str = "", group_name: str = "", sender: str = "unknown",
                        kid_ids: str = "", forward: bool = False, skip_logging: bool = False,
                        force_actions: bool = False):
    """Called by the WhatsApp bot when a video arrives in a watched group."""
    file_bytes = await file.read()
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    temp_path = DATA_DIR / "temp" / f"{uuid.uuid4()}{suffix}"
    try:
        async with aiofiles.open(temp_path, "wb") as f:
            await f.write(file_bytes)

        db_settings = get_settings()
        global_threshold = float(db_settings.get("confidence_threshold", "0.35"))
        kid_id_list, kid_names, group_name = _resolve_kids(kid_ids, group_id, group_name, db_settings)

        if not kid_id_list:
            return {"matched": False, "faces_detected": 0, "matches": [],
                    "error": "No kids configured for this group"}

        thresholds = _resolve_thresholds(kid_id_list, global_threshold)
        face_service = request.app.state.face_service
        result = await asyncio.get_running_loop().run_in_executor(
            None, face_service.analyze_video, str(temp_path), kid_id_list, thresholds
        )
        best_frame_bytes = result.pop("best_frame_bytes", None) or _extract_first_frame(str(temp_path))
        matched_kids, best_confidence = _enrich_matches(result, kid_names)

        if force_actions:
            result["matched"] = True
            if not matched_kids:
                matched_kids = [{"kid_id": k, "kid_name": kid_names.get(k, k)} for k in kid_id_list]
            forward = True

        matched_photo_path = ""
        thumbnail_filename = ""
        google_photos_url = ""
        whatsapp_message_id = ""
        forwarded = False
        gp_saved = False
        if best_frame_bytes and db_settings.get("thumbnails_enabled", "true") != "false":
            thumbnail_filename = _save_thumbnail(
                best_frame_bytes, **_thumbnail_annotations(matched_kids, result, is_video=True)
            )
        if result.get("matched"):
            video_filename = file.filename or "video.mp4"
            matched_photo_path = save_matched_photo(
                file_bytes, group_name, [m["kid_name"] for m in matched_kids], db_settings,
                original_filename=video_filename
            )
            gp_saved, google_photos_url = await save_to_google_photos(file_bytes, group_name, matched_kids, db_settings,
                                                   filename=video_filename)
            if not matched_photo_path and db_settings.get("save_photos_enabled") == "true":
                print("[backend] Local folder save failed or path not set", flush=True)
            if not gp_saved and db_settings.get("google_photos_enabled") == "true":
                print("[backend] Google Photos upload failed", flush=True)
            forward_to = db_settings.get("forward_to_id")
            if forward and forward_to:
                forwarded, fwd_err, whatsapp_message_id = await _forward_media(
                    forward_to, file_bytes, matched_kids, best_confidence, is_video=True
                )
                if fwd_err:
                    result["forward_error"] = fwd_err

        result["forwarded"] = forwarded
        result["saved_to_folder"] = bool(matched_photo_path)
        result["saved_to_gp"] = gp_saved
        if not skip_logging:
            row_id = log_activity(
                photo_filename=file.filename or "video.mp4",
                sender=sender or "unknown",
                group_name=group_name or group_id or "unknown",
                faces_detected=result.get("faces_detected", 0),
                matched=result.get("matched", False),
                confidence=best_confidence,
                forwarded=forwarded,
                saved_to_gp=gp_saved,
                kid_names=", ".join(m["kid_name"] for m in matched_kids),
                matched_photo_path=matched_photo_path,
                thumbnail_filename=thumbnail_filename,
                manually_matched=force_actions,
                whatsapp_message_id=whatsapp_message_id,
                google_photos_url=google_photos_url,
                matched_face_bbox=_matched_face_bbox_json(matched_kids),
            )
            _save_original(file_bytes, row_id, suffix)
            if result.get("matched"):
                _save_analyzed_frame(best_frame_bytes, row_id)
        return result
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/myne/rerun/{activity_id}")
async def rerun_actions(activity_id: int):
    """Re-run all configured actions (forward, Google Photos, local save) for a logged photo."""
    row = get_activity_by_id(activity_id)
    if not row:
        raise HTTPException(status_code=404, detail="Activity row not found")

    media_path = _find_original_media_path(activity_id, row)
    try:
        media_bytes = media_path.read_bytes() if media_path is not None else None
    except OSError:
        media_bytes = None
    if not media_bytes:
        raise HTTPException(status_code=404, detail="Original media no longer available (retention period may have expired)")

    is_video = media_path.suffix.lower() in _VIDEO_EXTS
    settings = get_settings()
    matched_kids = [{"kid_name": n.strip(), "kid_id": n.strip()}
                    for n in (row.kid_names or "").split(",") if n.strip()]
    group_name = row.group_name or ""
    forward_to = settings.get("forward_to_id", "")

    gp_task = save_to_google_photos(media_bytes, group_name, matched_kids, settings,
                                    filename=media_path.name if is_video else "")
    fwd_task = (
        _forward_media(forward_to, media_bytes, matched_kids, row.confidence or 0.0, is_video=is_video)
        if forward_to else None
    )
    saved_to_folder = save_matched_photo(media_bytes, group_name,
                                         [k["kid_name"] for k in matched_kids], settings,
                                         original_filename=media_path.name)
    tasks = [gp_task] + ([fwd_task] if fwd_task else [])
    task_results = await asyncio.gather(*tasks, return_exceptions=True)

    gp_ok, _ = task_results[0] if not isinstance(task_results[0], Exception) else (False, "")
    forwarded, fwd_err, _ = (task_results[1] if fwd_task and not isinstance(task_results[1], Exception)
                          else (False, None, ""))

    if not row.matched:
        mark_activity_manually_matched(activity_id)

    result: dict = {"forwarded": forwarded, "saved_to_folder": saved_to_folder, "saved_to_gp": bool(gp_ok)}
    if fwd_err:
        result["forward_error"] = fwd_err
    return result


@app.post("/api/myne/activity/{activity_id}/false-positive")
async def mark_false_positive(activity_id: int, request: Request):
    """Mark or unmark an activity entry as a false positive, optionally deleting local files
    and/or teaching the matcher that the matched face is NOT the given kid (negative example)."""
    body = await request.json()
    is_false_positive = body.get("is_false_positive", False)
    delete_local_files = body.get("delete_local_files", False)
    add_negative_example = body.get("add_negative_example", False)

    row = get_activity_by_id(activity_id)
    if not row:
        raise HTTPException(status_code=404, detail="Activity row not found")

    # Only matched entries can be marked as false positive
    if not row.matched and is_false_positive:
        raise HTTPException(status_code=400, detail="Only matched entries can be marked as false positive")

    # Add negative example(s) BEFORE any file deletion, using the bbox captured at match time
    negative_example_added = False
    if add_negative_example and is_false_positive:
        media_path, bboxes = _matched_bboxes_with_media(activity_id, row)
        if media_path is not None:
            face_service = request.app.state.face_service
            for kid_id, bbox in bboxes.items():
                found = face_service.get_embedding_at_bbox(str(media_path), bbox)
                if found is not None:
                    embedding, *_ = found
                    face_service.add_negative_embedding(kid_id, embedding)
                    negative_example_added = True

    # Update the database
    mark_activity_false_positive(activity_id, is_false_positive)

    # Delete local files if requested
    deleted_files = []
    if delete_local_files and is_false_positive:
        # Delete from saved folder
        if row.matched_photo_path:
            try:
                matched_path = Path(row.matched_photo_path)
                if matched_path.exists():
                    matched_path.unlink()
                    deleted_files.append(str(matched_path))
            except Exception as e:
                print(f"[backend] Failed to delete matched photo: {e}", flush=True)

        # Delete from originals directory
        if ORIGINALS_DIR.exists():
            for original_file in ORIGINALS_DIR.glob(f"{activity_id}.*"):
                try:
                    original_file.unlink()
                    deleted_files.append(str(original_file))
                except Exception as e:
                    print(f"[backend] Failed to delete original: {e}", flush=True)

    # Send WhatsApp reaction if marking as false positive and message ID exists
    reacted = False
    if is_false_positive and row.whatsapp_message_id:
        forward_to = get_settings().get("forward_to_id", "")
        if forward_to:
            try:
                async with httpx.AsyncClient(timeout=90.0) as hx:
                    resp = await hx.post(f"{BOT_API_URL}/react", json={
                        "to": forward_to,
                        "message_id": row.whatsapp_message_id,
                        "emoji": "❌"
                    })
                reacted = resp.is_success
                if not reacted:
                    print(f"[backend] WhatsApp reaction failed ({resp.status_code}): {resp.text}", flush=True)
            except Exception as e:
                print(f"[backend] Failed to send WhatsApp reaction: {e}", flush=True)

    return {
        "ok": True,
        "is_false_positive": is_false_positive,
        "deleted_files": deleted_files,
        "google_photos_url": row.google_photos_url or "",
        "reacted": reacted,
        "negative_example_added": negative_example_added,
    }


@app.post("/api/myne/activity/{activity_id}/confirm-match")
async def confirm_match(activity_id: int, request: Request):
    """Confirm a true-positive match. Auto-enrolls the matched face as a new positive photo
    for that kid (quality/dedup gated), sharpening future matches — low-friction reward path,
    the counterpart to marking a false positive."""
    row = get_activity_by_id(activity_id)
    if not row:
        raise HTTPException(status_code=404, detail="Activity row not found")
    if not row.matched:
        raise HTTPException(status_code=400, detail="Only matched entries can be confirmed")
    if row.is_false_positive:
        raise HTTPException(status_code=400, detail="Cannot confirm an entry marked as false positive")

    added_to_pool = False
    media_path, bboxes = _matched_bboxes_with_media(activity_id, row)
    if media_path is not None:
        face_service = request.app.state.face_service
        for kid_id, bbox in bboxes.items():
            outcome = face_service.add_confirmed_embedding(kid_id, str(media_path), bbox, source_label=f"activity_{activity_id}")
            if outcome.get("added"):
                added_to_pool = True
                meta = load_kid_meta(kid_id)
                meta[outcome["photo_id"]] = {
                    "photo_id": outcome["photo_id"],
                    "filename": outcome["filename"],
                    "enrolled_at": datetime.now(timezone.utc).isoformat(),
                }
                save_kid_meta(kid_id, meta)
            else:
                print(f"[backend] Confirmed match not added to pool ({outcome.get('reason')}) for kid {kid_id}", flush=True)

    mark_activity_confirmed(activity_id)
    return {"ok": True, "confirmed": True, "added_to_pool": added_to_pool}


_log_file_handle = None


def _setup_file_logging(log_path: Path) -> None:
    import builtins
    global _log_file_handle
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _log_file_handle = open(str(log_path), "a", encoding="utf-8", buffering=1)

        # Intercept all print() calls — works on any Python runtime
        _orig_print = builtins.print
        def _tee_print(*args, **kwargs):
            _orig_print(*args, **kwargs)
            if kwargs.get("file") is None:
                try:
                    sep = kwargs.get("sep", " ")
                    end = kwargs.get("end", "\n")
                    _log_file_handle.write(sep.join(str(a) for a in args) + end)
                except Exception:
                    pass
        builtins.print = _tee_print

        # Also capture uvicorn's logging-based access/error logs
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
            lgr = logging.getLogger(name)
            fh = logging.FileHandler(str(log_path), encoding="utf-8")
            fh.setFormatter(fmt)
            lgr.addHandler(fh)

        _log_file_handle.write(f"=== Backend started at {datetime.utcnow().isoformat()}Z ===\n")
    except Exception as e:
        logging.getLogger("uvicorn.error").warning(f"[backend] Could not set up file logging: {e}")


def _rotate_logs():
    for p in LOG_PATHS.values():
        try:
            if p.exists() and p.stat().st_size > _LOG_MAX_BYTES:
                text = p.read_bytes()
                p.write_bytes(text[-_LOG_MAX_BYTES // 2:])
        except Exception:
            pass


def _tail_bytes(path: Path, n_lines: int) -> list[str]:
    """Return last n_lines from a file using pure Python — no external tools needed."""
    try:
        with open(str(path), "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            chunk = min(size, n_lines * 200)
            f.seek(max(0, size - chunk))
            data = f.read()
        lines = data.decode("utf-8", errors="replace").splitlines()
        return lines[-n_lines:]
    except Exception:
        return []


@app.get("/api/logs/debug")
async def debug_logs():
    result = {"data_dir": str(DATA_DIR), "logs_dir": str(LOGS_DIR)}
    for svc, p in LOG_PATHS.items():
        result[svc] = {
            "path": str(p),
            "exists": p.exists(),
            "size": p.stat().st_size if p.exists() else -1,
            "first_100": p.read_text(encoding="utf-8", errors="replace")[:200] if p.exists() else None,
        }
    result["logs_dir_exists"] = LOGS_DIR.exists()
    result["logs_dir_contents"] = [str(x) for x in LOGS_DIR.iterdir()] if LOGS_DIR.exists() else []
    return result


@app.get("/api/logs")
async def get_logs(service: str = "backend", lines: int = 300):
    log_path = LOG_PATHS.get(service)
    if not log_path:
        raise HTTPException(status_code=400, detail="Unknown service")
    if not log_path.exists():
        return {"lines": [], "service": service}
    result = await asyncio.get_running_loop().run_in_executor(
        None, _tail_bytes, log_path, lines
    )
    return {"lines": result, "service": service}


@app.get("/api/logs/stream")
async def stream_logs(service: str = "backend"):
    log_path = LOG_PATHS.get(service)
    if not log_path:
        raise HTTPException(status_code=400, detail="Unknown service")

    async def event_generator():
        try:
            # Send last 100 lines first
            initial = await asyncio.get_running_loop().run_in_executor(
                None, _tail_bytes, log_path, 100
            )
            for line in initial:
                yield f"data: {json.dumps(line)}\n\n"

            # Then follow new lines
            file_size = log_path.stat().st_size if log_path.exists() else 0
            while True:
                await asyncio.sleep(1)
                if not log_path.exists():
                    continue
                new_size = log_path.stat().st_size
                if new_size > file_size:
                    with open(str(log_path), "rb") as f:
                        f.seek(file_size)
                        new_data = f.read(new_size - file_size)
                    file_size = new_size
                    for line in new_data.decode("utf-8", errors="replace").splitlines():
                        yield f"data: {json.dumps(line)}\n\n"
                elif new_size < file_size:
                    file_size = new_size
        except asyncio.CancelledError:
            pass

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/failed-media")
async def list_failed_media():
    """List all media files that failed to process (timeout, error, etc.)."""
    failed_dir = DATA_DIR / "failed"
    if not failed_dir.exists():
        return {"files": []}
    try:
        files = []
        for f in sorted(failed_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if f.is_file():
                stat = f.stat()
                files.append({
                    "filename": f.name,
                    "size": stat.st_size,
                    "timestamp": datetime.fromtimestamp(stat.st_mtime).isoformat() + "Z",
                    "is_video": f.suffix.lower() in _VIDEO_EXTS,
                })
        return {"files": files}
    except Exception as e:
        return {"files": [], "error": str(e)}


@app.post("/api/failed-media/{filename}/retry")
async def retry_failed_media(request: Request, filename: str, kid_ids: str = ""):
    """Retry processing a failed media file."""
    if not re.match(r'^[a-zA-Z0-9_א-ת.-]+$', filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    failed_dir = DATA_DIR / "failed"
    file_path = failed_dir / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    is_video = file_path.suffix.lower() in _VIDEO_EXTS
    db_settings = get_settings()

    if not kid_ids:
        all_kids = load_kids()
        kid_ids = ",".join(k["id"] for k in all_kids)

    global_threshold = float(db_settings.get("confidence_threshold", "0.35"))
    kid_id_list = [k.strip() for k in kid_ids.split(",") if k.strip()]
    kid_names = {k["id"]: k["name"] for k in load_kids()}
    thresholds = _resolve_thresholds(kid_id_list, global_threshold)

    face_service = request.app.state.face_service
    file_bytes = file_path.read_bytes()

    temp_path = DATA_DIR / "temp" / f"{uuid.uuid4()}{file_path.suffix}"
    try:
        temp_path.write_bytes(file_bytes)

        if is_video:
            result = await asyncio.get_running_loop().run_in_executor(
                None, face_service.analyze_video, str(temp_path), kid_id_list, thresholds
            )
            best_frame_bytes = result.pop("best_frame_bytes", None) or _extract_first_frame(str(temp_path))
        else:
            result = await asyncio.get_running_loop().run_in_executor(
                None, face_service.analyze_photo, str(temp_path), kid_id_list, thresholds
            )
            best_frame_bytes = file_bytes

        matched_kids, best_confidence = _enrich_matches(result, kid_names)

        thumbnail_filename = ""
        if best_frame_bytes and db_settings.get("thumbnails_enabled", "true") != "false":
            thumbnail_filename = _save_thumbnail(
                best_frame_bytes, **_thumbnail_annotations(matched_kids, result, is_video)
            )

        matched_photo_path = ""
        google_photos_url = ""
        whatsapp_message_id = ""
        gp_saved = False
        forwarded = False

        if result.get("matched"):
            group_name = filename.split("_", 2)[-1].rsplit(".", 1)[0].replace("_", " ")
            matched_photo_path = save_matched_photo(
                file_bytes, group_name, [m["kid_name"] for m in matched_kids], db_settings,
                original_filename=filename
            )
            gp_saved, google_photos_url = await save_to_google_photos(file_bytes, group_name, matched_kids, db_settings,
                                                   filename=filename if is_video else "")
            forward_to = db_settings.get("forward_to_id")
            if forward_to:
                forwarded, fwd_err, whatsapp_message_id = await _forward_media(
                    forward_to, file_bytes, matched_kids, best_confidence, is_video=is_video
                )
                if fwd_err:
                    result["forward_error"] = fwd_err

        result["forwarded"] = forwarded
        result["saved_to_folder"] = bool(matched_photo_path)
        result["saved_to_gp"] = gp_saved

        row_id = log_activity(
            photo_filename=filename,
            sender="retry",
            group_name=filename.split("_", 2)[-1].rsplit(".", 1)[0].replace("_", " "),
            faces_detected=result.get("faces_detected", 0),
            matched=result.get("matched", False),
            confidence=best_confidence,
            forwarded=forwarded,
            saved_to_gp=gp_saved,
            kid_names=", ".join(m["kid_name"] for m in matched_kids),
            matched_photo_path=matched_photo_path,
            thumbnail_filename=thumbnail_filename,
            manually_matched=True,
            whatsapp_message_id=whatsapp_message_id,
            google_photos_url=google_photos_url,
            matched_face_bbox=_matched_face_bbox_json(matched_kids),
        )
        _save_original(file_bytes, row_id, file_path.suffix)
        if is_video and result.get("matched"):
            _save_analyzed_frame(best_frame_bytes, row_id)

        # Delete from failed directory on success
        file_path.unlink()

        return result
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/wa-logout")
async def wa_logout():
    async with httpx.AsyncClient(timeout=10.0) as hx:
        r = await hx.post(f"{BOT_API_URL}/wa-logout")
        return r.json()


@app.post("/api/wa-disconnect")
async def wa_disconnect():
    async with httpx.AsyncClient(timeout=10.0) as hx:
        r = await hx.post(f"{BOT_API_URL}/wa-disconnect")
        return r.json()


@app.post("/api/wa-connect")
async def wa_connect():
    async with httpx.AsyncClient(timeout=10.0) as hx:
        r = await hx.post(f"{BOT_API_URL}/wa-connect")
        return r.json()
