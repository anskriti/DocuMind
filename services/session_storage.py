
import os
import shutil
from pathlib import Path

from vercel.blob import sync as blob


LOCAL_SESSIONS_DIRECTORY = Path("data/sessions")

BLOB_ACCESS = "private"


def _has_env(name):
    return bool(os.getenv(name, "").strip())


def _is_vercel_runtime():
    return _has_env("VERCEL")


def blob_storage_enabled():
    """
    Static-token authentication or Vercel OIDC authentication.
    """

    has_static_token = (
        _has_env("BLOB_READ_WRITE_TOKEN")
        or _has_env("VERCEL_BLOB_READ_WRITE_TOKEN")
    )

    has_oidc_configuration = (
        _has_env("BLOB_STORE_ID")
        and _has_env("VERCEL_OIDC_TOKEN")
    )

    return has_static_token or has_oidc_configuration


def _storage_configuration_error():
    """
    Return a diagnostic message without exposing secret values.
    """

    return (
        "Vercel Blob storage is not correctly configured for this "
        "function. Environment variable availability: "
        f"BLOB_STORE_ID={_has_env('BLOB_STORE_ID')}, "
        f"VERCEL_OIDC_TOKEN={_has_env('VERCEL_OIDC_TOKEN')}, "
        f"BLOB_READ_WRITE_TOKEN={_has_env('BLOB_READ_WRITE_TOKEN')}, "
        f"VERCEL_BLOB_READ_WRITE_TOKEN="
        f"{_has_env('VERCEL_BLOB_READ_WRITE_TOKEN')}. "
        "Check the Production environment variables and redeploy."
    )


def _require_storage_configuration():
    """
    Never use local filesystem persistence in Vercel.
    """

    if _is_vercel_runtime() and not blob_storage_enabled():
        raise RuntimeError(_storage_configuration_error())


def get_blob_path(session_id, filename):
    return f"sessions/{session_id}/{filename}"


def is_blob_not_found_error(error):
    return error.__class__.__name__ == "BlobNotFoundError"


def restore_session_files(session_id, destination_directory):
    """
    Restore a session's FAISS index and metadata
    from private Blob or local storage.

    Returns True if restored.
    Returns False if the session does not exist.
    """

    _require_storage_configuration()

    destination = Path(destination_directory)
    destination.mkdir(parents=True, exist_ok=True)

    filenames = [
        "faiss_index.bin",
        "metadata.pkl"
    ]

    if blob_storage_enabled():

        downloaded_files = []

        for filename in filenames:

            pathname = get_blob_path(session_id, filename)

            try:
                result = blob.get_blob(
                    pathname,
                    access=BLOB_ACCESS
                )

                (destination / filename).write_bytes(
                    result.body
                )

                downloaded_files.append(filename)

            except Exception as error:

                if is_blob_not_found_error(error):
                    continue

                raise

        if not downloaded_files:
            return False

        if len(downloaded_files) != len(filenames):
            raise RuntimeError(
                "Incomplete session data found in Blob storage."
            )

        return True

    # Local development fallback only.
    source = LOCAL_SESSIONS_DIRECTORY / session_id

    if not source.exists():
        return False

    existing_files = [
        filename
        for filename in filenames
        if (source / filename).exists()
    ]

    if not existing_files:
        return False

    if len(existing_files) != len(filenames):
        raise RuntimeError(
            "Incomplete local session data found."
        )

    for filename in filenames:
        shutil.copy2(
            source / filename,
            destination / filename
        )

    return True


def save_session_files(session_id, source_directory):
    """
    Persist FAISS index and metadata
    to private Vercel Blob or local storage.
    """

    _require_storage_configuration()

    source = Path(source_directory)

    filenames = [
        "faiss_index.bin",
        "metadata.pkl"
    ]

    for filename in filenames:

        if not (source / filename).exists():
            raise FileNotFoundError(
                f"Session file missing: {filename}"
            )

    if blob_storage_enabled():

        for filename in filenames:

            pathname = get_blob_path(session_id, filename)

            blob.put_blob(
                pathname,
                (source / filename).read_bytes(),
                access=BLOB_ACCESS,
                allow_overwrite=True
            )

        return

    # Local development fallback only.
    destination = LOCAL_SESSIONS_DIRECTORY / session_id
    destination.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        shutil.copy2(
            source / filename,
            destination / filename
        )
