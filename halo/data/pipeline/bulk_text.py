"""Arrow input and output for packed text using a compatible bulk BPE tokenizer."""

import hashlib
import logging
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import version

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers import __version__ as tokenizers_version
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.model_loading.tokenizer_backend import gigatoken

logger = logging.getLogger(__name__)

try:
    import awkward as ak
except ImportError:
    ak = None

# Gigatoken's fast Nemotron pre-tokenizer was validated against this complete model,
# merge table, added-token table, and preprocessing configuration.
_VERIFIED_BACKEND_SHA256 = "09cb931bc995f3c3241983c8f224d7a0ba02a985f529216f32ebc1866f8d6ae1"
_BULK_VERSION = "0.9.0"

# The pinned Hugging Face regex engine and Gigatoken's ICU 2.2.0 assign
# different Nemotron regex classes to these scalars. Use the stock encoder
# for affected documents so pre-tokenization cannot change token IDs.
_UNICODE_CLASS_DIFFERENCES = (
    r"[\x{295}\x{88F}\x{C5C}\x{CDC}\x{1ACF}-\x{1ADD}\x{1AE0}-\x{1AEB}"
    r"\x{A7CE}-\x{A7CF}\x{A7D2}\x{A7D4}\x{A7F1}\x{10940}-\x{10959}"
    r"\x{10EC5}-\x{10EC7}\x{10EFA}-\x{10EFB}\x{11B60}-\x{11B67}"
    r"\x{11DB0}-\x{11DDB}\x{11DE0}-\x{11DE9}\x{16EA0}-\x{16EB8}"
    r"\x{16EBB}-\x{16ED3}\x{16FF2}-\x{16FF6}\x{187F8}-\x{187FF}"
    r"\x{18D09}-\x{18D1E}\x{18D80}-\x{18DF2}\x{1E6C0}-\x{1E6DE}"
    r"\x{1E6E0}-\x{1E6F5}\x{1E6FE}-\x{1E6FF}\x{2B73A}-\x{2B73F}"
    r"\x{2CEA2}-\x{2CEAD}\x{323B0}-\x{33479}]"
)


@lru_cache(maxsize=1)
def _load_bulk_encoder(backend_json: bytes):
    return gigatoken.Tokenizer.from_json(backend_json)


def _arrow_strings(strings: pa.StringArray):
    """View the Arrow UTF-8 buffers in the layout accepted by the bulk encoder."""
    _, offsets, data = strings.buffers()
    offsets = np.frombuffer(offsets, dtype=np.int32, count=len(strings) + 1, offset=strings.offset * 4)
    characters = ak.contents.NumpyArray(np.frombuffer(data, dtype=np.uint8), parameters={"__array__": "char"})
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets.astype(np.int64)), characters, parameters={"__array__": "string"}
        )
    )


def build_bulk_text_batch(tokenizer, text_field: str, eos_id: int | None) -> Callable[[pa.Table], pa.Table] | None:
    """Build the packed-text map for the validated Nemotron tokenizer and encoder pair."""
    if gigatoken is None or ak is None or type(tokenizer) is not TokenizersBackend or tokenizer.split_special_tokens:
        return None
    backend = tokenizer.backend_tokenizer
    if backend.padding is not None or backend.truncation is not None or backend.encode_special_tokens:
        return None
    if tokenizers_version != "0.23.1" or version("gigatoken") != _BULK_VERSION:
        return None
    backend_json = backend.to_str().encode()
    if hashlib.sha256(backend_json).hexdigest() != _VERIFIED_BACKEND_SHA256:
        return None

    model_max_length = tokenizer.model_max_length
    warned = tokenizer.deprecation_warnings.get("sequence-length-is-longer-than-the-specified-maximum", False)
    # Fork workers inherit the parsed model. Spawn workers load it once on first use.
    # The encoding call always uses the sequential Rust path so no Rayon pool crosses a fork.
    _load_bulk_encoder(backend_json)
    encoder = None

    def columns_for(values: pa.ListArray) -> pa.Table:
        bits = pa.array(np.ones(len(values.values), dtype=np.int8))
        mask = pa.ListArray.from_arrays(values.offsets, bits)
        return pa.table({"input_ids": values, "attention_mask": mask})

    def encode(table: pa.Table) -> pa.Table:
        nonlocal encoder, warned
        ids_type = pa.list_(pa.int32())
        column = table.column(text_field)
        strings = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        nonempty = pc.greater(pc.binary_length(strings), 0)
        if strings.null_count or pc.any(pc.invert(nonempty)).as_py():
            strings = pc.filter(strings, nonempty)
        if not len(strings):
            return columns_for(pa.array([], type=ids_type))
        if encoder is None:
            encoder = _load_bulk_encoder(backend_json)
        requires_stock = pc.match_substring_regex(strings, _UNICODE_CLASS_DIFFERENCES)
        if pc.any(requires_stock).as_py():
            stock_rows = pc.filter(strings, requires_stock)
            batch = backend.encode_batch(stock_rows.to_pylist(), add_special_tokens=False)
            tokens = ak.values_astype(ak.Array([item.ids for item in batch]), np.uint32)
            if len(stock_rows) < len(strings):
                bulk_rows = pc.filter(strings, pc.invert(requires_stock))
                bulk_tokens = encoder.encode_batch(_arrow_strings(bulk_rows), parallel=False)
                # Restore document order after joining the two encoders' output.
                stock_mask = requires_stock.to_numpy(zero_copy_only=False)
                order = np.empty(len(strings), dtype=np.int64)
                order[~stock_mask] = np.arange(len(bulk_rows), dtype=np.int64)
                order[stock_mask] = len(bulk_rows) + np.arange(len(stock_rows), dtype=np.int64)
                tokens = ak.concatenate((bulk_tokens, tokens), axis=0)[order]
        else:
            tokens = encoder.encode_batch(_arrow_strings(strings), parallel=False)
        lengths = ak.to_numpy(ak.num(tokens))
        longest = int(lengths.max())
        if model_max_length and longest > model_max_length and not warned:
            logger.warning("Tokenized document length %d exceeds the model maximum of %d.", longest, model_max_length)
            warned = True
        if eos_id is not None:
            tokens = ak.concatenate((tokens, np.full((len(strings), 1), eos_id, dtype=np.uint32)), axis=1)
        elif not lengths.all():
            tokens = tokens[lengths != 0]
        values = ak.to_arrow(tokens, list_to32=True, extensionarray=False)
        # The verified vocabulary fits int32. Viewing its unsigned IDs avoids copying the token buffer.
        values = values.view(ids_type)
        return columns_for(values)

    return encode
