"""SGLang multimodal wide-pad shared-prefix cache fix.

Target upstream method:
    ``sglang.srt.managers.schedule_batch.Req.bind_multimodal_cache_namespace``

Problem
-------
Upstream SGLang unconditionally overwrites ``req.cache_salt`` with
``"sglang-mm-v1:" + structured_digest((user_salt, ordered_mm_identities)).hex()``
whenever ``req.multimodal_inputs.mm_items`` is non-empty. In a long multi-turn
text conversation (e.g. 300K-420K tokens), appending a first image (0->1) or an
additional image (1->2) changes ``cache_salt`` globally, causing RadixCache /
HiCache prefix matching to drop to 0 and recompute the entire prompt prefill.

Fix
---
When every multimodal item already has its full wide-pad sentinel sequence
(4 x 62-bit = 248 bits of SHA-256 identity) written verbatim into
``req.origin_input_ids`` at its declared ``offsets`` (as DeepSeek-V4.1's
``pad_mm_tokens`` does), keep ``req.cache_salt = req._user_cache_salt`` so
earlier text and earlier images remain reusable in the shared prefix tree.

For short spans (< 4 tokens), missing offsets, unpadded token sequences, or
when ``SGLANG_MM_WIDE_PAD_SHARED_PREFIX=0``, fall back to the original
``sglang-mm-v1:`` namespace isolation.

Usage
-----
Option A (source replacement):
    Replace ``Req.bind_multimodal_cache_namespace`` in
    ``python/sglang/srt/managers/schedule_batch.py`` with
    ``bind_multimodal_cache_namespace`` below (or apply
    ``sglang-mm-wide-pad-shared-prefix.patch``).

Option B (zero-invasive runtime hook, e.g. from ``sitecustomize.py``):
    from sglang_mm_wide_pad_shared_prefix import install
    install()
"""

from __future__ import annotations

import os
from typing import Any, Sequence


ENV_VAR = "SGLANG_MM_WIDE_PAD_SHARED_PREFIX"
MIN_WIDE_PAD_TOKENS = 4


def is_fully_wide_padded(
    origin_input_ids: Sequence[int],
    mm_items: Sequence[Any],
) -> bool:
    """Return True iff every media span carries its full >=4-token wide-pad sentinel."""
    n_ids = len(origin_input_ids)
    if not n_ids or not mm_items:
        return False

    for item in mm_items:
        item.set_pad_value()
        pads = item.padding_values()
        if len(pads) < MIN_WIDE_PAD_TOKENS or not item.offsets:
            return False
        pad_len = len(pads)
        for start, end in item.offsets:
            span_end = min(end + 1, n_ids)
            if (
                start < 0
                or span_end - start < pad_len
                or tuple(origin_input_ids[start : start + pad_len]) != pads
            ):
                return False
    return True


def bind_multimodal_cache_namespace(self: Any) -> None:
    """Drop-in replacement for ``Req.bind_multimodal_cache_namespace``."""
    if self.multimodal_inputs is not None and self.multimodal_inputs.mm_items:
        if os.environ.get(ENV_VAR, "1") != "0" and is_fully_wide_padded(
            self.origin_input_ids,
            self.multimodal_inputs.mm_items,
        ):
            self.cache_salt = self._user_cache_salt
            return

        from sglang.srt.multimodal.cache.digest import structured_digest

        identities = tuple(
            item.cache_key for item in self.multimodal_inputs.mm_items
        )
        self.cache_salt = (
            "sglang-mm-v1:"
            + structured_digest((self._user_cache_salt, identities)).hex()
        )


def install() -> bool:
    """Monkey-patch ``sglang.srt.managers.schedule_batch.Req`` idempotently.

    Returns ``True`` if the patch was applied, or ``False`` if already active.
    """
    from sglang.srt.managers import schedule_batch

    req_cls = schedule_batch.Req
    if getattr(req_cls.bind_multimodal_cache_namespace, "_mm_wide_pad_fixed", False):
        return False

    if not hasattr(req_cls, "_orig_bind_multimodal_cache_namespace"):
        req_cls._orig_bind_multimodal_cache_namespace = (
            req_cls.bind_multimodal_cache_namespace
        )

    bind_multimodal_cache_namespace._mm_wide_pad_fixed = True  # type: ignore[attr-defined]
    req_cls.bind_multimodal_cache_namespace = bind_multimodal_cache_namespace
    return True


def uninstall() -> bool:
    """Restore the original ``Req.bind_multimodal_cache_namespace`` if patched."""
    from sglang.srt.managers import schedule_batch

    req_cls = schedule_batch.Req
    orig = getattr(req_cls, "_orig_bind_multimodal_cache_namespace", None)
    if orig is None:
        return False

    req_cls.bind_multimodal_cache_namespace = orig
    return True
