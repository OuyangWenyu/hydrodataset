"""Typed exceptions raised by HydroDataset read APIs.

The public read methods intentionally distinguish four failure modes:

``StationNotFoundError``
    The requested basin/station id is not present in the selected dataset.
``VariableNotFoundError``
    The requested standard/raw variable is unknown or absent from the store.
``DatasetPermissionError``
    The caller is not allowed to read the store (local ACL or S3 access denied).
``DatasetNotReadyError``
    The cache/release is missing or could not be prepared.  Published-release
    variants also derive from the more specific ``ReleaseNotReadyError``.

All classes derive from :class:`HydroDatasetError`.  The station/variable
errors also derive from ``ValueError``, and permission errors from
``PermissionError``, so callers that used the previous broad exception types
continue to work.
"""

from __future__ import annotations

import errno
from typing import Iterable, Optional


class HydroDatasetError(Exception):
    """Base class for errors raised by hydrodataset readers."""


class DatasetNotReadyError(HydroDatasetError):
    """The requested cache or published dataset is not available yet."""

    def __init__(
        self,
        message: str,
        *,
        dataset: Optional[str] = None,
        store: Optional[str] = None,
    ):
        super().__init__(message)
        self.dataset = dataset
        self.store = store


class DatasetPermissionError(HydroDatasetError, PermissionError):
    """The caller does not have permission to access the dataset."""

    def __init__(
        self,
        message: str,
        *,
        dataset: Optional[str] = None,
        operation: Optional[str] = None,
    ):
        super().__init__(message)
        self.dataset = dataset
        self.operation = operation


class StationNotFoundError(HydroDatasetError, ValueError):
    """One or more requested stations are absent from the selected dataset."""

    def __init__(
        self,
        message: str,
        *,
        missing: Optional[Iterable[str]] = None,
        dataset: Optional[str] = None,
        kind: Optional[str] = None,
    ):
        super().__init__(message)
        self.missing = [str(item) for item in (missing or [])]
        self.dataset = dataset
        self.kind = kind


class VariableNotFoundError(HydroDatasetError, ValueError):
    """One or more requested variables are unknown or absent from the store."""

    def __init__(
        self,
        message: str,
        *,
        missing: Optional[Iterable[str]] = None,
        dataset: Optional[str] = None,
        kind: Optional[str] = None,
    ):
        super().__init__(message)
        self.missing = [str(item) for item in (missing or [])]
        self.dataset = dataset
        self.kind = kind


# S3 error codes raised directly by botocore (when s3fs has not translated
# them into PermissionError yet) or by compatible object stores.
_PERMISSION_ERROR_CODES = frozenset(
    {
        "AccessDenied",
        "AccessDeniedException",
        "AccountProblem",
        "AllAccessDisabled",
        "AuthorizationHeaderMalformed",
        "ExpiredToken",
        "InvalidAccessKeyId",
        "InvalidSecurity",
        "InvalidToken",
        "SignatureDoesNotMatch",
        "UnauthorizedOperation",
        "Forbidden",
    }
)


def is_permission_error(exc: BaseException) -> bool:
    """Return True for local and S3-compatible permission failures.

    The helper deliberately avoids importing botocore: it only inspects the
    conventional ``response["Error"]["Code"]`` structure on botocore
    ``ClientError`` instances, which also makes it easy to test with plain
    exceptions.
    """
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (
        errno.EACCES,
        errno.EPERM,
    ):
        return True

    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = str(error.get("Code", ""))
            if code in _PERMISSION_ERROR_CODES:
                return True
        metadata = response.get("ResponseMetadata")
        if isinstance(metadata, dict):
            status = metadata.get("HTTPStatusCode")
            if status in (401, 403):
                return True
    return False


def as_permission_error(
    exc: BaseException,
    *,
    dataset: Optional[str] = None,
    operation: str = "reading data",
) -> Optional[DatasetPermissionError]:
    """Translate a permission failure into ``DatasetPermissionError``.

    Returns ``None`` when ``exc`` is not a permission failure, so callers can
    use this as a classifier before re-raising the original exception.
    """
    if isinstance(exc, DatasetPermissionError):
        return exc
    if not is_permission_error(exc):
        return None
    target = f" for dataset '{dataset}'" if dataset else ""
    return DatasetPermissionError(
        f"Permission denied while {operation}{target}.",
        dataset=dataset,
        operation=operation,
    )
