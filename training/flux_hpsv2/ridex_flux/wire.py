"""Size-bounded NPZ transport for the single HPSv2 reward service."""

import io
import json
import zipfile

import numpy as np


MAX_BYTES = 64 * 1024 * 1024


def encode_payload(metadata: dict, arrays: dict) -> bytes:
    if not isinstance(metadata, dict) or not isinstance(arrays, dict):
        raise TypeError("metadata and arrays must be dictionaries")
    encoded = {"metadata": np.frombuffer(json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8)}
    for name, value in arrays.items():
        if not isinstance(name, str) or not name or name == "metadata":
            raise ValueError("invalid array name")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError("object arrays are forbidden")
        encoded[name] = array
    stream = io.BytesIO()
    np.savez_compressed(stream, **encoded)
    body = stream.getvalue()
    if len(body) > MAX_BYTES:
        raise ValueError("payload exceeds 64 MiB")
    return body


def decode_payload(body: bytes) -> tuple[dict, dict]:
    if not isinstance(body, bytes) or len(body) > MAX_BYTES:
        raise ValueError("invalid or oversized payload")
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
                raise ValueError("expanded payload exceeds 64 MiB")
        with np.load(io.BytesIO(body), allow_pickle=False) as payload:
            if "metadata" not in payload:
                raise ValueError("missing metadata")
            raw = payload["metadata"]
            if raw.dtype != np.uint8 or raw.ndim != 1:
                raise ValueError("metadata must be uint8 JSON")
            metadata = json.loads(raw.tobytes().decode("utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be an object")
            arrays = {name: payload[name] for name in payload.files if name != "metadata"}
    except (zipfile.BadZipFile, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed NPZ payload") from exc
    return metadata, arrays
