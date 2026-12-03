"""Tensor access for legacy and layer-based Transformers DynamicCache."""
import torch
from transformers.cache_utils import DynamicLayer


def has_cache_tensors(cache):
    return hasattr(cache, 'layers') or hasattr(cache, 'key_cache')


def cache_tensors(cache, kind):
    legacy = 'key_cache' if kind == 'keys' else 'value_cache'
    if hasattr(cache, legacy):
        return getattr(cache, legacy)
    return [getattr(layer, kind) if getattr(layer, kind) is not None else torch.empty(0)
            for layer in cache.layers]


def set_cache_tensor(cache, kind, index, tensor):
    legacy = 'key_cache' if kind == 'keys' else 'value_cache'
    if hasattr(cache, legacy):
        getattr(cache, legacy)[index] = tensor
        return
    while len(cache.layers) <= index:
        cache.layers.append(DynamicLayer())
    layer = cache.layers[index]
    if not layer.is_initialized:
        try:
            layer.lazy_initialization(tensor)
        except TypeError:
            layer.lazy_initialization(tensor, tensor)
    setattr(layer, kind, tensor)


def set_cache_tensors(cache, kind, tensors):
    legacy = 'key_cache' if kind == 'keys' else 'value_cache'
    if hasattr(cache, legacy):
        setattr(cache, legacy, tensors)
        return
    for i, tensor in enumerate(tensors):
        set_cache_tensor(cache, kind, i, tensor)
    del cache.layers[len(tensors):]


def cache_seq_length(cache):
    if cache is None:
        return 0
    if hasattr(cache, 'get_seq_length'):
        return cache.get_seq_length()
    return cache[0][0].shape[2]
