"""
context.py — Context overflow manager

When a conversation gets long, the KV cache (key-value attention cache)
grows and eventually fills RAM. Normal behavior: context gets truncated.
You lose the beginning of the conversation.

TierLLM behavior: overflow the KV cache to SSD.
The oldest (coldest) context chunks get paged out.
When needed again, they're prefetched back.

This gives effectively unlimited context length,
limited only by your SSD space.
"""

import os
import json
import time
import struct
import tempfile
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class ContextChunk:
    """A chunk of KV cache that can be stored in RAM or on SSD."""

    def __init__(self, chunk_id: int, tokens: List[int], kv_data: bytes):
        self.chunk_id   = chunk_id
        self.tokens     = tokens        # token IDs in this chunk
        self.kv_data    = kv_data       # raw KV cache bytes (from llama.cpp)
        self.last_used  = time.time()
        self.on_disk    = False
        self.disk_path  = None


class ContextManager:
    """
    Manages context across RAM and SSD.
    
    Strategy:
    - Keep the MOST RECENT context chunks in RAM (hot)
    - Page out OLDEST chunks to SSD when RAM pressure is high
    - Reload from SSD when those old chunks are needed again
    
    This is essentially a small LRU cache backed by SSD.
    """

    def __init__(self, max_ram_chunks: int = 4, ssd_path: str = None, chunk_size: int = 512):
        """
        max_ram_chunks: how many context chunks to keep in RAM at once
        ssd_path:       where to store overflowed chunks on SSD
        chunk_size:     tokens per chunk
        """
        self.max_ram_chunks = max_ram_chunks
        self.chunk_size     = chunk_size
        self.chunks: Dict[int, ContextChunk] = {}
        self._next_id       = 0
        self._total_tokens  = 0
        self._ssd_hits      = 0
        self._ram_hits      = 0

        # Set up SSD overflow directory
        if ssd_path is None:
            ssd_path = tempfile.gettempdir()
        self.overflow_dir = Path(ssd_path) / "tierllm_ctx"
        self.overflow_dir.mkdir(parents=True, exist_ok=True)

    def add_tokens(self, tokens: List[int], kv_data: bytes) -> int:
        """
        Add new tokens + their KV cache data.
        Returns chunk_id for reference.
        Automatically evicts old chunks to SSD if RAM is full.
        """
        chunk_id = self._next_id
        self._next_id       += 1
        self._total_tokens  += len(tokens)

        chunk = ContextChunk(chunk_id, tokens, kv_data)
        self.chunks[chunk_id] = chunk

        # Evict oldest RAM chunks if over limit
        self._maybe_evict()

        return chunk_id

    def get_kv(self, chunk_id: int) -> Optional[bytes]:
        """
        Retrieve KV cache data for a chunk.
        Loads from SSD if it was evicted.
        """
        chunk = self.chunks.get(chunk_id)
        if chunk is None:
            return None

        if chunk.on_disk:
            # Reload from SSD
            self._load_from_disk(chunk)
            self._ssd_hits += 1
        else:
            self._ram_hits += 1

        chunk.last_used = time.time()
        return chunk.kv_data

    def get_all_tokens(self) -> List[int]:
        """Returns all tokens in conversation order, regardless of where KV data lives."""
        all_chunks = sorted(self.chunks.values(), key=lambda c: c.chunk_id)
        tokens = []
        for chunk in all_chunks:
            tokens.extend(chunk.tokens)
        return tokens

    def _maybe_evict(self):
        """
        Evict oldest RAM-resident chunks to SSD if over max_ram_chunks.
        Keeps the most recently used chunks in RAM.
        """
        ram_chunks = [c for c in self.chunks.values() if not c.on_disk]

        while len(ram_chunks) > self.max_ram_chunks:
            # Find least recently used
            lru = min(ram_chunks, key=lambda c: c.last_used)
            self._evict_to_disk(lru)
            ram_chunks = [c for c in self.chunks.values() if not c.on_disk]

    def _evict_to_disk(self, chunk: ContextChunk):
        """Write a chunk's KV data to SSD and free RAM."""
        path = self.overflow_dir / f"chunk_{chunk.chunk_id}.kv"

        token_bytes = json.dumps(chunk.tokens).encode()
        token_len   = len(token_bytes)

        with open(path, "wb") as f:
            # Header: chunk_id (4 bytes) + token_json_length (4 bytes)
            # Storing the JSON byte length lets _load_from_disk find the KV
            # offset without re-encoding chunk.tokens (which could differ).
            f.write(struct.pack("<II", chunk.chunk_id, token_len))
            f.write(token_bytes)
            f.write(chunk.kv_data)

        chunk.disk_path = str(path)
        chunk.kv_data   = None   # free RAM
        chunk.on_disk   = True

    def _load_from_disk(self, chunk: ContextChunk):
        """Reload a chunk's KV data from SSD back into RAM."""
        if not chunk.disk_path or not os.path.exists(chunk.disk_path):
            return

        with open(chunk.disk_path, "rb") as f:
            # Read header: chunk_id + token_json_length
            chunk_id, token_len = struct.unpack("<II", f.read(8))
            # Skip exactly token_len bytes (the encoded token JSON)
            # FIX: use the stored token_len from the header, not re-encode chunk.tokens.
            # The original bug re-encoded chunk.tokens to compute the skip offset,
            # which would be wrong if tokens were modified after eviction.
            f.seek(8 + token_len)
            chunk.kv_data = f.read()

        chunk.on_disk = False

    def truncate_oldest(self, keep_tokens: int):
        """
        Remove oldest chunks when context exceeds a hard limit.
        Last resort — normally we never need this with SSD overflow.
        """
        sorted_chunks = sorted(self.chunks.values(), key=lambda c: c.chunk_id)
        total = sum(len(c.tokens) for c in sorted_chunks)

        while total > keep_tokens and sorted_chunks:
            oldest = sorted_chunks.pop(0)
            total -= len(oldest.tokens)
            if oldest.disk_path and os.path.exists(oldest.disk_path):
                os.remove(oldest.disk_path)
            del self.chunks[oldest.chunk_id]
            self._total_tokens -= len(oldest.tokens)

    def cleanup(self):
        """Remove all SSD overflow files. Call on shutdown."""
        for chunk in self.chunks.values():
            if chunk.disk_path and os.path.exists(chunk.disk_path):
                os.remove(chunk.disk_path)
        self.chunks.clear()

    def stats(self) -> dict:
        ram_chunks  = sum(1 for c in self.chunks.values() if not c.on_disk)
        disk_chunks = sum(1 for c in self.chunks.values() if c.on_disk)
        return {
            "total_tokens":  self._total_tokens,
            "total_chunks":  len(self.chunks),
            "ram_chunks":    ram_chunks,
            "disk_chunks":   disk_chunks,
            "ram_hits":      self._ram_hits,
            "ssd_hits":      self._ssd_hits,
        }


if __name__ == "__main__":
    print("=== Context Manager Demo ===\n")

    ctx = ContextManager(max_ram_chunks=3)

    # Simulate adding context chunks
    for i in range(8):
        fake_tokens = list(range(i * 10, (i + 1) * 10))
        fake_kv     = os.urandom(1024 * 1024)  # 1MB fake KV data
        cid = ctx.add_tokens(fake_tokens, fake_kv)
        s   = ctx.stats()
        print(f"  Added chunk {cid} | RAM={s['ram_chunks']} | SSD={s['disk_chunks']} | tokens={s['total_tokens']}")

    print(f"\nFinal stats: {ctx.stats()}")
    print(f"All tokens: {len(ctx.get_all_tokens())} total")
    ctx.cleanup()
