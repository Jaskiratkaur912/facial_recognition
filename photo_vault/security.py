"""Security primitives for the Photo Vault.

Implements Version 6.0 spec controls:
- Strict canonical UUIDv4 and SHA-256 hex validation
- Path-containment checks against vault root
- Decompression-bomb guard & magic-byte format validation (JPEG, MPO frame 0, PNG)
- Safe handling of 16-bit grayscale and alpha-channel images
- Shared ProcessPoolExecutor(max_workers=2) decoding with timeout, crash recovery,
  POSIX RLIMIT_AS memory cap, and Windows Job Object per-worker memory cap
- Clean pixel re-encoding to strip EXIF/XMP/ICC/polyglot payloads (compress_level=1)
- Streaming SHA-256 hashing & constant-time comparison
- 32-byte HMAC-SHA256 binding with key_id and signed created_at_utc
- Owner-only permissions: 0o400 files, 0o700 directories
- Temp-file write + fsync + non-overwriting move
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import multiprocessing
import os
import stat
import tempfile
import threading
import uuid
import warnings
from concurrent.futures import (
    CancelledError,
    ProcessPoolExecutor,
    TimeoutError as FutureTimeoutError,
)
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from .exceptions import (
    DecompressionBombError,
    InvalidHashError,
    InvalidUUIDError,
    PathTraversalError,
    ValidationError,
    WorkerExecutionError,
)

FORMAT_TO_EXTENSION = {
    "JPEG": ".jpg",
    "MPO": ".jpg",
    "PNG": ".png",
}

_REQUIRED_HMAC_KEY_BYTES = 32

# Keep handle alive for the lifetime of each Windows worker process.
_WINDOWS_JOB_HANDLE = None


def _apply_windows_job_memory_limit(memory_limit_mb: int) -> None:
    """Attach the current Windows worker process to a Job Object memory limit.

    NOTE: Have a teammate or mentor review the ctypes structure layout and
    behavior on your target Windows edition before real operational use.
    """
    global _WINDOWS_JOB_HANDLE
    if os.name != "nt" or memory_limit_mb <= 0:
        return

    import ctypes
    from ctypes import wintypes

    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JobObjectExtendedLimitInformation = 9

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = memory_limit_mb * 1024 * 1024

    ok = kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        err = ctypes.get_last_error()
        kernel32.CloseHandle(job)
        raise OSError(err, "SetInformationJobObject failed")

    ok = kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    if not ok:
        err = ctypes.get_last_error()
        kernel32.CloseHandle(job)
        raise OSError(err, "AssignProcessToJobObject failed")

    _WINDOWS_JOB_HANDLE = job


def _worker_pool_init(max_image_pixels: int, memory_limit_mb: int) -> None:
    """Initialize each worker process in the shared ProcessPoolExecutor."""
    Image.MAX_IMAGE_PIXELS = max_image_pixels
    if memory_limit_mb > 0:
        if os.name == "posix":
            import resource

            limit_bytes = memory_limit_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        elif os.name == "nt":
            _apply_windows_job_memory_limit(memory_limit_mb)


def _worker_sanitise_task(
    raw_bytes: bytes,
    max_file_bytes: int,
    max_image_pixels: int,
    max_dimension: int,
    allowed_formats: Tuple[str, ...],
) -> Tuple[str, object]:
    """Top-level picklable task executed inside the shared ProcessPoolExecutor."""
    try:
        result = sanitise_image_bytes(
            raw_bytes,
            max_file_bytes=max_file_bytes,
            max_image_pixels=max_image_pixels,
            max_dimension=max_dimension,
            allowed_formats=allowed_formats,
        )
        return ("ok", result)
    except Exception as exc:
        return ("err", (type(exc).__name__, str(exc)))


class SanitiseWorkerPool:
    """Thread-safe shared ProcessPoolExecutor(max_workers=2) with hang/crash rebuild."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        max_image_pixels: int,
        memory_limit_mb: int,
        timeout_seconds: float,
    ) -> None:
        self._max_workers = max_workers
        self._max_image_pixels = max_image_pixels
        self._memory_limit_mb = memory_limit_mb
        self._timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max_workers)
        self._executor: ProcessPoolExecutor | None = None
        self._generation = 0

    def _create_executor(self) -> ProcessPoolExecutor:
        ctx = multiprocessing.get_context("spawn")
        return ProcessPoolExecutor(
            max_workers=self._max_workers,
            mp_context=ctx,
            initializer=_worker_pool_init,
            initargs=(self._max_image_pixels, self._memory_limit_mb),
        )

    def _ensure_executor(self) -> Tuple[ProcessPoolExecutor, int]:
        with self._lock:
            if self._executor is None:
                self._executor = self._create_executor()
            return self._executor, self._generation

    def _force_kill_and_reset(self, failed_generation: int) -> None:
        with self._lock:
            if self._executor is None or self._generation != failed_generation:
                return
            old = self._executor
            self._executor = None
            self._generation += 1

        # Terminate any lingering worker processes before releasing the pool.
        processes = getattr(old, "_processes", None)
        if isinstance(processes, dict):
            for proc in list(processes.values()):
                try:
                    if proc.is_alive():
                        proc.kill()
                except Exception:
                    pass
        try:
            old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            old = self._executor
            self._executor = None
            self._generation += 1
        if old is not None:
            try:
                old.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass

    def submit_sanitise(
        self,
        raw_bytes: bytes,
        *,
        max_file_bytes: int,
        max_image_pixels: int,
        max_dimension: int,
        allowed_formats: Tuple[str, ...],
    ) -> Tuple[bytes, str, int, int]:
        with self._slots:  # timeout starts only once a worker is free
            return self._submit(
                raw_bytes,
                max_file_bytes=max_file_bytes,
                max_image_pixels=max_image_pixels,
                max_dimension=max_dimension,
                allowed_formats=allowed_formats,
            )

    def _submit(
        self,
        raw_bytes: bytes,
        *,
        max_file_bytes: int,
        max_image_pixels: int,
        max_dimension: int,
        allowed_formats: Tuple[str, ...],
    ) -> Tuple[bytes, str, int, int]:
        executor, gen = self._ensure_executor()
        try:
            future = executor.submit(
                _worker_sanitise_task,
                raw_bytes,
                max_file_bytes,
                max_image_pixels,
                max_dimension,
                allowed_formats,
            )
            status, payload = future.result(timeout=self._timeout_seconds)
        except FutureTimeoutError as exc:
            self._force_kill_and_reset(gen)
            raise WorkerExecutionError(
                f"Image sanitisation worker timed out after {self._timeout_seconds}s; pool rebuilt."
            ) from exc
        except (BrokenProcessPool, CancelledError, OSError, EOFError) as exc:
            self._force_kill_and_reset(gen)
            raise WorkerExecutionError(
                f"Image sanitisation worker interrupted ({type(exc).__name__}); pool rebuilt."
            ) from exc

        if status == "ok":
            return payload  # type: ignore[return-value]

        err_type, err_msg = payload  # type: ignore[misc]
        if err_type == "DecompressionBombError":
            raise DecompressionBombError(err_msg)
        if err_type == "ValidationError":
            raise ValidationError(err_msg)
        raise WorkerExecutionError(f"Worker error ({err_type}): {err_msg}")


def validate_uuid4(value: str, label: str = "uuid") -> str:
    """Validate that `value` is a strict canonical lowercase UUIDv4 string."""
    if not isinstance(value, str):
        raise InvalidUUIDError(f"{label} must be a string.")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise InvalidUUIDError(f"{label} contains forbidden path characters.")
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise InvalidUUIDError(f"{label} is not a valid UUID: {value!r}") from exc
    if parsed.version != 4:
        raise InvalidUUIDError(f"{label} must be a UUIDv4 (got version {parsed.version}).")
    canonical = str(parsed)
    if value.lower() != canonical:
        raise InvalidUUIDError(f"{label} must be in canonical hyphenated UUIDv4 form.")
    return canonical


def generate_uuid4() -> str:
    """Generate a new canonical UUIDv4 string."""
    return str(uuid.uuid4())


def validate_sha256_hex(value: str, label: str = "sha256") -> str:
    """Validate that `value` is a 64-character hexadecimal SHA-256 digest."""
    if not isinstance(value, str):
        raise InvalidHashError(f"{label} must be a hex string.")
    cleaned = value.strip().lower()
    if len(cleaned) != 64:
        raise InvalidHashError(f"{label} must be exactly 64 hex characters.")
    try:
        int(cleaned, 16)
    except ValueError as exc:
        raise InvalidHashError(f"{label} contains non-hexadecimal characters.") from exc
    return cleaned


def validate_hmac_key(hmac_key: bytes, hmac_key_id: str) -> Tuple[bytes, str]:
    """Require an exact 32-byte HMAC key and non-empty key identifier."""
    if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) != _REQUIRED_HMAC_KEY_BYTES:
        raise ValidationError(
            f"hmac_key must be bytes of exact length {_REQUIRED_HMAC_KEY_BYTES}."
        )
    if not isinstance(hmac_key_id, str) or not hmac_key_id.strip():
        raise ValidationError("hmac_key_id must be a non-empty string.")
    return bytes(hmac_key), hmac_key_id.strip()


def load_hmac_key_from_keyring(service_name: str, hmac_key_id: str) -> bytes:
    """Load a hex-encoded 32-byte HMAC key from the OS keyring (lazy import)."""
    try:
        import keyring  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ValidationError(
            "The 'keyring' package is required to load HMAC keys from OS Keyring."
        ) from exc

    raw_hex = keyring.get_password(service_name, hmac_key_id)
    if raw_hex is None:
        raise ValidationError(
            f"No HMAC key found in OS Keyring for service={service_name!r}, id={hmac_key_id!r}."
        )
    try:
        key_bytes = bytes.fromhex(raw_hex.strip())
    except ValueError as exc:
        raise ValidationError("HMAC key stored in OS Keyring is not valid hex.") from exc
    validate_hmac_key(key_bytes, hmac_key_id)
    return key_bytes


def ensure_within_root(target: os.PathLike, root: os.PathLike) -> None:
    """Assert that `target` resolves strictly inside `root`."""
    root_str = str(Path(root).resolve())
    target_str = str(Path(target).resolve())
    if os.name == "nt":
        # Windows Path.resolve() can intermittently prepend '\\?\' under concurrent access.
        root_str = root_str.removeprefix("\\\\?\\")
        target_str = target_str.removeprefix("\\\\?\\")
    resolved_root = Path(root_str)
    resolved_target = Path(target_str)
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise PathTraversalError(
            f"Resolved path {resolved_target} escapes vault root {resolved_root}."
        ) from exc


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file in chunks and return its lowercase hex SHA-256 digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    """Constant-time string comparison for ASCII hex hashes and HMAC signatures."""
    try:
        a_bytes = a.encode("ascii")
        b_bytes = b.encode("ascii")
    except (AttributeError, UnicodeEncodeError):
        return False
    return hmac.compare_digest(a_bytes, b_bytes)


def compute_derivative_hmac(
    hmac_key: bytes,
    *,
    hmac_key_id: str,
    case_uuid: str,
    person_uuid: str,
    parent_image_uuid: str,
    parent_raw_sha256: str,
    derivative_uuid: str,
    derivative_sha256: str,
    operation: str,
    watermark_text: str,
    created_at_utc: str,
) -> str:
    """Bind a derivative, its parent hash, key ID, and creation time via HMAC-SHA256."""
    key_bytes, key_id = validate_hmac_key(hmac_key, hmac_key_id)
    payload = {
        "case_uuid": case_uuid,
        "created_at_utc": created_at_utc,
        "derivative_sha256": derivative_sha256,
        "derivative_uuid": derivative_uuid,
        "hmac_key_id": key_id,
        "operation": operation,
        "parent_image_uuid": parent_image_uuid,
        "parent_raw_sha256": parent_raw_sha256,
        "person_uuid": person_uuid,
        "watermark_text": watermark_text,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(key_bytes, canonical, hashlib.sha256).hexdigest()


def _convert_to_clean_rgb(img: Image.Image) -> Image.Image:
    """Convert supported image modes to 8-bit RGB without corrupting 16-bit or alpha data."""
    mode = img.mode

    if mode == "RGB":
        return Image.frombytes("RGB", img.size, img.tobytes())

    if mode == "L":
        rgb = img.convert("RGB")
        return Image.frombytes("RGB", rgb.size, rgb.tobytes())

    if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
        scaled = img.point(lambda val: val * (1.0 / 256.0), mode="L").convert("RGB")
        return Image.frombytes("RGB", scaled.size, scaled.tobytes())

    if mode in ("RGBA", "LA", "PA"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba).convert("RGB")
        return Image.frombytes("RGB", composited.size, composited.tobytes())

    if mode == "P":
        if "transparency" in img.info:
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(background, rgba).convert("RGB")
            return Image.frombytes("RGB", composited.size, composited.tobytes())
        rgb = img.convert("RGB")
        return Image.frombytes("RGB", rgb.size, rgb.tobytes())

    if mode in ("CMYK", "YCbCr"):
        rgb = img.convert("RGB")
        return Image.frombytes("RGB", rgb.size, rgb.tobytes())

    raise ValidationError(f"Unsupported image pixel mode {mode!r}; refusing unsafe conversion.")


def sanitise_image_bytes(
    raw_bytes: bytes,
    *,
    max_file_bytes: int,
    max_image_pixels: int,
    max_dimension: int,
    allowed_formats: Tuple[str, ...] = ("JPEG", "MPO", "PNG"),
) -> Tuple[bytes, str, int, int]:
    """Validate, decompression-guard, strip EXIF, and re-encode image bytes to clean PNG."""
    if not raw_bytes:
        raise ValidationError("Uploaded image data is empty.")
    if len(raw_bytes) > max_file_bytes:
        raise ValidationError(
            f"Image size ({len(raw_bytes)} bytes) exceeds limit ({max_file_bytes} bytes)."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                detected_format = (img.format or "").upper()
                if detected_format not in allowed_formats:
                    raise ValidationError(
                        f"Unsupported image format {detected_format!r}. "
                        f"Allowed: {', '.join(allowed_formats)}."
                    )

                if detected_format == "MPO":
                    img.seek(0)

                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ValidationError("Image has invalid zero or negative dimensions.")
                if width > max_dimension or height > max_dimension:
                    raise DecompressionBombError(
                        f"Image dimensions ({width}x{height}) exceed max dimension "
                        f"({max_dimension}px)."
                    )
                if width * height > max_image_pixels:
                    raise DecompressionBombError(
                        f"Image pixel count ({width * height}) exceeds limit "
                        f"({max_image_pixels} pixels)."
                    )

                img.load()
                transposed = ImageOps.exif_transpose(img)
                clean_img = _convert_to_clean_rgb(transposed)
                clean_width, clean_height = clean_img.size

                out = io.BytesIO()
                clean_img.save(out, format="PNG", compress_level=1)
                return out.getvalue(), detected_format, clean_width, clean_height

    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DecompressionBombError("Image rejected by decompression-bomb guard.") from exc
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ValidationError("Uploaded file is not a valid or readable JPEG/MPO/PNG image.") from exc


def enhance_working_image(png_bytes: bytes, operation: str) -> bytes:
    """Run deterministic OpenCV enhancements on a clean working PNG.

    - CLAHE: OpenCV `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` on LAB L-channel.
    - DENOISE: OpenCV `cv2.bilateralFilter(bgr, d=9, sigmaColor=75, sigmaSpace=75)`.
    """
    if operation not in ("CLAHE", "DENOISE"):
        raise ValidationError(f"Unsupported derivative operation: {operation!r}.")

    try:
        import cv2  # type: ignore[import-untyped]
        import numpy as np
    except ImportError as exc:
        raise ValidationError(
            "OpenCV (opencv-python-headless) and NumPy are required for CLAHE/DENOISE "
            "enhancements. Refusing to fall back to a different algorithm."
        ) from exc

    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValidationError("Could not decode working PNG bytes with OpenCV.")

    if operation == "CLAHE":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        merged = cv2.merge((l_enhanced, a_ch, b_ch))
        out_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    else:
        out_bgr = cv2.bilateralFilter(bgr, d=9, sigmaColor=75, sigmaSpace=75)

    ok, encoded = cv2.imencode(".png", out_bgr)
    if not ok:
        raise ValidationError(f"Failed to encode {operation} derivative image as PNG.")
    return encoded.tobytes()


def apply_watermark(png_bytes: bytes, watermark_text: str) -> Tuple[bytes, int, int]:
    """Overlay a legible watermark scaled proportionally to image dimensions."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        base = img.convert("RGBA")
        width, height = base.size

        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        font_size = max(12, min(64, int(min(width, height) * 0.055)))
        font = ImageFont.load_default(size=font_size)

        bbox = draw.textbbox((0, 0), watermark_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_y = max(6, font_size // 3)
        band_height = text_h + 2 * pad_y

        draw.rectangle(
            [(0, max(0, height - band_height)), (width, height)],
            fill=(0, 0, 0, 175),
        )
        text_x = max(8, (width - text_w) // 2)
        text_y = max(0, height - band_height + pad_y - bbox[1])
        draw.text((text_x, text_y), watermark_text, fill=(255, 255, 255, 240), font=font)

        watermarked = Image.alpha_composite(base, overlay).convert("RGB")
        out = io.BytesIO()
        watermarked.save(out, format="PNG", compress_level=1)
        return out.getvalue(), width, height


def set_read_only(path: os.PathLike) -> None:
    """Set owner-only read-only permissions (0o400 on POSIX; read-only on Windows)."""
    os.chmod(path, stat.S_IRUSR)


def set_dir_private(path: os.PathLike) -> None:
    """Set owner-only directory permissions (0o700 on POSIX)."""
    if os.name != "nt":
        os.chmod(path, stat.S_IRWXU)


def set_writable(path: os.PathLike) -> None:
    """Restore owner write permission so a file can be lawfully erased."""
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def is_file_read_only(path: os.PathLike) -> bool:
    """Check whether the OS reports the file as read-only for the owner."""
    mode = os.stat(path).st_mode
    return (mode & stat.S_IWUSR) == 0


def mkdir_private(path: Path) -> None:
    """Create directory tree and tighten new directories to owner-only (0o700)."""
    to_tighten = []
    cur = path
    while not cur.exists():
        to_tighten.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    path.mkdir(parents=True, exist_ok=True)
    for d in to_tighten:
        set_dir_private(d)


def write_bytes_no_overwrite_readonly(path: Path, data: bytes) -> None:
    """Write bytes to a temp file, fsync, move into place without overwriting, then chmod 0o400."""
    mkdir_private(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(tmp_path, path)
        else:
            os.link(tmp_path, path)
            os.unlink(tmp_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    set_read_only(path)


def write_json_overwrite(path: Path, payload: dict) -> None:
    """Write a JSON state file safely via temp file + replace (for erasure journal)."""
    mkdir_private(path.parent)
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
