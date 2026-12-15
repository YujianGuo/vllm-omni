import torch
import torch_npu
from types import SimpleNamespace as NS
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import ForwardContext, BatchDescriptor, override_forward_context
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_omni.platforms.npu.attention.static_shape_decode import install_into_ascend_aclgraph, current_capacity
from vllm_omni.platforms.npu.ascend_warmup_patch import _probe_soc_name

torch.npu.set_device(0)
print("DEVICE", torch.npu.get_device_name(0), "SOC", _probe_soc_name(), "CAPACITY", current_capacity(), flush=True)
assert current_capacity() is None
install_into_ascend_aclgraph()
mode = CUDAGraphMode.PIECEWISE
desc = BatchDescriptor(num_tokens=4)
ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, cudagraph_runtime_mode=mode, batch_descriptor=desc)
def make_wrapper(stage, spec):
    w = ACLGraphWrapper.__new__(ACLGraphWrapper)
    w.vllm_config = NS(model_config=NS(model_stage=stage), speculative_config=spec)
    w.runtime_mode = mode
    w.concrete_aclgraph_entries = {}
    w.aclgraph_options = NS(debug_log_enable=False, gc_disable=False, weak_ref_output=False)
    w.graph_pool = None
    w.enable_super_kernel = False
    w.enable_enpu = True
    w.use_eagle = False
    w.is_debugging_mode = False
    calls = []
    def run(x):
        calls.append(1)
        return x + 1
    w.runnable = run
    return w, calls
x = torch.arange(4, dtype=torch.float32, device="npu")
torch.npu.synchronize()
w, calls = make_wrapper("thinker", None)
with override_forward_context(ctx):
    y = w(x)
    torch.npu.synchronize()
    assert w.concrete_aclgraph_entries[desc].aclgraph is not None
    print("CAPTURE_OK", "python_calls", len(calls), "capture_output", y.cpu().tolist(), flush=True)
    y_replay = w(x)
    torch.npu.synchronize()
    print("FIRST_REPLAY", y_replay.cpu().tolist(), flush=True)
    assert torch.equal(y_replay.cpu(), torch.arange(4, dtype=torch.float32) + 1)
    x.copy_(torch.full((4,), 8.0, device="npu"))
    y2 = w(x)
    torch.npu.synchronize()
    assert len(calls) == 1
    assert torch.equal(y2.cpu(), torch.full((4,), 9.0))
    print("REPLAY_OK", "python_calls", len(calls), "output", y2.cpu().tolist(), flush=True)
    t, tcalls = make_wrapper("tts", {"method": "ngram", "num_speculative_tokens": 2})
    t1 = t(x)
    t2 = t(x)
    torch.npu.synchronize()
    assert len(tcalls) == 2 and not t.concrete_aclgraph_entries
    assert torch.equal(t1.cpu(), t2.cpu())
    print("TALKER_KSTEP_EAGER_OK", "python_calls", len(tcalls), "entries", len(t.concrete_aclgraph_entries), flush=True)
print("ALL_PASS", flush=True)
