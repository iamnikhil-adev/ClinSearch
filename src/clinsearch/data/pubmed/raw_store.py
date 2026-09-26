"""Content-addressed local filesystem storage for raw PubMed EFetch XML payloads."""

import hashlib
import os
import tempfile
from pathlib import Path

from clinsearch.data.pubmed.models import RawPubMedResponse


class RawPubMedStore:
    """Manages raw PubMed XML archival using content-addressed filenames.

    Each raw XML payload is named strictly by the SHA-256 digest of its exact
    raw bytes, guaranteeing deterministic naming, deduplication, and corruption
    resistance. File writes are performed atomically.
    """

    def __init__(self, base_dir: Path | str) -> None:
        self._base_dir = Path(base_dir).resolve()

    @property
    def base_dir(self) -> Path:
        """Return the base storage directory."""
        return self._base_dir

    def compute_hash(self, raw_content: bytes) -> str:
        """Compute the hexadecimal SHA-256 digest of raw byte content."""
        return hashlib.sha256(raw_content).hexdigest()

    def get_target_path(self, raw_content: bytes, *, extension: str = ".xml") -> Path:
        """Return the deterministic content-addressed path for given raw bytes."""
        sha256_hex = self.compute_hash(raw_content)
        ext = extension if extension.startswith(".") else f".{extension}"
        return self._base_dir / f"{sha256_hex}{ext}"

    def save(
        self,
        response: RawPubMedResponse,
        *,
        overwrite: bool = False,
        exist_ok: bool = False,
    ) -> Path:
        """Atomically save raw PubMed response bytes to a content-addressed file.

        Parameters
        ----------
        response : RawPubMedResponse
            The raw response value object containing raw_content bytes.
        overwrite : bool, default False
            Whether to overwrite an existing file at the target path.
        exist_ok : bool, default False
            If True and an identical file already exists at the target path,
            returns the path idempotently without raising an error.

        Returns
        -------
        Path
            Absolute path to the persisted raw XML file.

        Raises
        ------
        FileExistsError
            If target path exists and both overwrite and (exist_ok with identical bytes)
            are False.
        """
        self._base_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.get_target_path(response.raw_content)

        if target_path.exists():
            if exist_ok and target_path.read_bytes() == response.raw_content:
                return target_path
            if not overwrite:
                raise FileExistsError(
                    f"Raw PubMed file already exists at '{target_path}'. "
                    "Set overwrite=True or exist_ok=True to proceed."
                )

        # Atomic write: write to temporary file in the same directory, then rename
        temp_fd, temp_path_str = tempfile.mkstemp(
            prefix="tmp_raw_pubmed_",
            suffix=".tmp",
            dir=str(self._base_dir),
        )
        temp_path = Path(temp_path_str)
        try:
            with os.fdopen(temp_fd, "wb") as f:
                f.write(response.raw_content)
                f.flush()
                os.fsync(f.fileno())
            temp_path.replace(target_path)
        except BaseException:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise

        return target_path
