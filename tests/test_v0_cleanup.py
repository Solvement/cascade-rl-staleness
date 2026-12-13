from types import SimpleNamespace
import weakref

import pytest
import torch

from cascade.v0_cleanup import _close
from hpc.resume_probe import state_hash


def test_borrowed_callback_lifetime(monkeypatch):
    import gc
    import sys
    from cascade.v0_cleanup import pin_callbacks
    class Singleton:
        def python_malloc_callback(self, n):
            return n

        def python_free_callback(self, n):
            return n

    allocator = Singleton()
    shim = SimpleNamespace(CuMemAllocator=SimpleNamespace(get_instance=lambda: allocator))
    monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", shim)
    def borrowed():
        return weakref.ref(allocator.python_malloc_callback), weakref.ref(allocator.python_free_callback)
    stale = borrowed()
    gc.collect()
    assert all(ref() is None for ref in stale)
    pin_callbacks()
    first = borrowed()
    pin_callbacks()
    gc.collect()
    assert all(a() is b() and a()(11) == 11 for a, b in zip(first, borrowed(), strict=True))


def test_release_pool_before_allocator(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))

    class Owner:
        pass

    class Pool:
        def __init__(self, owner):
            self.owner = weakref.ref(owner)

        def __del__(self):
            events.append("free" if self.owner() else "dangling")

    def pair():
        owner = Owner()
        return Pool(owner), owner

    allocator = SimpleNamespace(allocator_and_pools={k: pair() for k in ("weights", "kv_cache")},
                                pointer_to_data={})
    executor = SimpleNamespace(is_sleeping=True, sleeping_tags={"weights", "kv_cache"})
    trainer = SimpleNamespace(llm=SimpleNamespace(llm_engine=SimpleNamespace(model_executor=executor),
                                                 wake_up=lambda tags: events.extend(tags)))
    _close(trainer, allocator, lambda: events.append("cleanup"), lambda e: events.append("release"))
    assert trainer.llm is None
    assert events == ["weights", "kv_cache", "release", "cleanup", "free", "free", "empty"]
    allocator.pointer_to_data[1] = "still live"
    trainer.llm = SimpleNamespace(llm_engine=SimpleNamespace(model_executor=SimpleNamespace(is_sleeping=False)))
    with pytest.raises(RuntimeError, match="remain"):
        _close(trainer, allocator, lambda: None, lambda e: None)


def test_v0_global_and_worker_references_are_released():
    from cascade.v0_cleanup import _release_worker
    rope = torch.nn.Linear(2, 2)
    cache = {"own": rope, "unrelated": torch.nn.Identity()}
    runner = SimpleNamespace(model=torch.nn.Sequential(rope), graph_runners=[{}])
    layer = SimpleNamespace(kv_cache=[1])
    shared = [torch.empty(2)]
    kv_alias = layer.kv_cache
    engine = SimpleNamespace(gpu_cache=shared)
    context = {"attention": layer}
    worker = SimpleNamespace(model_runner=runner, gpu_cache=[shared], cache_engine=[engine],
                             compilation_config=SimpleNamespace(static_forward_context=context))
    _release_worker(SimpleNamespace(driver_worker=SimpleNamespace(worker=worker)), cache)
    assert list(cache) == ["unrelated"] and runner.model is None
    assert not layer.kv_cache and not context and not worker.gpu_cache and not worker.cache_engine
    assert not shared and not kv_alias and not list(rope.parameters())


def test_primary_and_secondary_failure_are_both_visible(monkeypatch):
    from cascade import v0_cleanup
    def close(trainer):
        raise RuntimeError("remaining {'weights': 2}")
    def train(**kwargs):
        raise ValueError("original")
    monkeypatch.setattr(v0_cleanup, "close_engine", close)
    trainer = SimpleNamespace(llm=object(), train=train)
    with pytest.raises(ValueError, match="original") as exc:
        v0_cleanup.train_and_close(trainer, None)
    assert "remaining {'weights': 2}" in exc.value.__notes__[0]
    trainer.train = lambda **kwargs: None
    with pytest.raises(RuntimeError, match="remaining"):
        v0_cleanup.train_and_close(trainer, None)


def test_snapshot_state_equality():
    v = torch.arange(8, dtype=torch.bfloat16)
    x = {"v": v, "meta": (1, 2), 0: torch.tensor(3.)}
    assert state_hash(x) == state_hash(dict(reversed(list(x.items()))))
    for other in (v.float(), v.reshape(2, 4), v + 1):
        assert state_hash(dict(x, v=other)) != state_hash(x)


def test_probe_writes_real_before_rollout_and_request_fields(tmp_path, monkeypatch):
    import json
    from hpc import resume_probe

    def generate(self, prompts):
        self.record_request_seeds([self._request_seed(i) for i in range(len(prompts))])
        return [SimpleNamespace(token_ids=[p[0], 1], truncated=False) for p in prompts], 1., {}

    monkeypatch.setattr(resume_probe, "snapshot", lambda *a: {"cpu": {"saved": "s", "loaded": "s"}})
    monkeypatch.setattr(resume_probe.train.CascadeTrainer, "_sample_rollout", generate)
    probe = object.__new__(resume_probe.ProbeTrainer)
    probe.model = torch.nn.Linear(2, 2)
    probe.args = SimpleNamespace(output_dir=tmp_path, seed=100, per_device_train_batch_size=2)
    probe.state = SimpleNamespace(global_step=8, max_steps=96)
    probe.run_spec = {"stage": "S1", "k": 1}
    probe.accumulation = 32
    probe._sample_rollout([[i] for i in range(64)])
    record = json.loads((tmp_path / "before-rollout.json").read_bytes())
    assert record["policy"] == state_hash(probe.model.state_dict())
    requests = [json.loads(row) for row in (tmp_path / "requests-9.jsonl").read_text().splitlines()]
    assert [q["request_seed"] for q in requests] == list(range(100000812, 100000876))
    assert requests[63]["token_ids"] == [63, 1]
