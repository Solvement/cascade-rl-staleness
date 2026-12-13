"""Ordered teardown of the one-rank vLLM 0.8.5 V0 sleep allocator on torch 2.6."""
import gc
from collections import Counter
import traceback
import weakref

import torch


def pin_callbacks():
    # v0.8.5 csrc/cumem_allocator.cpp borrows both Python callables without
    # INCREF. An instance alone does NOT retain the transient bound methods.
    # Keep exactly the objects that use_memory_pool will give init_module,
    # from before the first allocation until after the last pool destructor.
    from vllm.device_allocator.cumem import CuMemAllocator
    allocator = CuMemAllocator.get_instance()
    allocator.python_malloc_callback = allocator.python_malloc_callback
    allocator.python_free_callback = allocator.python_free_callback


def _release_worker(executor, rope_cache):
    # Single external-launcher V0 worker. Qwen3 get_rope caches a module
    # globally. Its buffers can keep weight blocks alive after engine GC.
    worker = executor.driver_worker.worker
    runner = worker.model_runner
    modules = tuple(runner.model.modules())
    owned = {id(module) for module in modules}
    keys = [k for k, v in rope_cache.items() if id(v) in owned]
    for key in keys:
        del rope_cache[key]
    context = worker.compilation_config.static_forward_context
    print(f"Releasing {len(keys)} cached rotary modules and {len(context)} attention bindings", flush=True)
    for layer in context.values():
        if hasattr(layer, "kv_cache"):
            if isinstance(layer.kv_cache, list):
                layer.kv_cache.clear()
            layer.kv_cache = []
    context.clear()
    runner.graph_runners.clear()
    # V0 shares the actual per-engine list among the worker, cache engines
    # and attention bindings. Drop the entries even if a list alias survives.
    for cache in worker.cache_engine or ():
        if isinstance(getattr(cache, "gpu_cache", None), list):
            cache.gpu_cache.clear()
    for cache in worker.gpu_cache or ():
        if isinstance(cache, list):
            cache.clear()
    worker.gpu_cache = None
    worker.cache_engine = []
    # Tear down the disposable inference replica only. A module may outlive
    # the engine through a registry or a bound weight-loader callback.
    for module in modules:
        module._parameters.clear()
        module._buffers.clear()
    runner.model = None


def _pool_report(allocator, phase):
    """Observe live vs inactive pool segments. Never free a raw pointer by hand."""
    for tag, (pool, _) in allocator.allocator_and_pools.items():
        segments = pool.snapshot()
        active = sum(segment["active_size"] for segment in segments)
        total = sum(segment["total_size"] for segment in segments)
        print(f"V0 {phase} {tag} segments={len(segments)} active={active} total={total} "
              f"use_count={pool.use_count()} owners={len(gc.get_referrers(pool))}", flush=True)


def _close(trainer, allocator, cleanup, release):
    # Each value is (MemPool, CUDAPluggableAllocator). CPython normally drops
    # the second tuple member first. Keep *all* allocator owners alive until
    # every pool has synchronously run its destructor and returned its blocks.
    owners = [pair[1] for pair in allocator.allocator_and_pools.values()]
    llm, trainer.llm = trainer.llm, None
    executor = llm.llm_engine.model_executor
    torch.cuda.synchronize()
    if executor.is_sleeping:
        # CUDA free callbacks need mapped handles. A failed wake may leave only
        # some tags asleep, so never map a tag twice.
        for tag in ("weights", "kv_cache"):
            if tag in executor.sleeping_tags:
                llm.wake_up(tags=[tag])
    torch.cuda.synchronize()
    pools = {tag: weakref.ref(pair[0]) for tag, pair in allocator.allocator_and_pools.items()}
    inspect = bool(pools) and all(hasattr(p(), "snapshot") for p in pools.values())
    if inspect:
        _pool_report(allocator, "mapped")
    release(executor)
    del executor, llm
    gc.collect()
    cleanup()
    torch.cuda.synchronize()
    gc.collect()
    if inspect:
        _pool_report(allocator, "released")
    allocator.allocator_and_pools.clear()
    gc.collect()
    held = [name for name, ref in pools.items() if ref() is not None]
    if held:
        print("V0 surviving pools", held, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if allocator.pointer_to_data or held:
        blocks = Counter(getattr(v, "tag", "unknown") for v in allocator.pointer_to_data.values())
        raise RuntimeError(f"vLLM V0 allocations remain after shutdown: {dict(blocks)} pools={held}")
    print(f"Closed {len(owners)} vLLM V0 pools with zero outstanding blocks", flush=True)


def close_engine(trainer):
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

    _close(trainer, CuMemAllocator.get_instance(), cleanup_dist_env_and_memory,
           lambda executor: _release_worker(executor, _ROPE_DICT))


def train_and_close(trainer, resume):
    try:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    except BaseException as original:
        if trainer.llm is not None:
            try:
                close_engine(trainer)
            except BaseException as secondary:
                original.add_note("Additional V0 teardown failure:\n" +
                                  "".join(traceback.format_exception(secondary, chain=False)))
        raise
    else:
        if trainer.llm is not None:
            close_engine(trainer)
