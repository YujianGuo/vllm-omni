from pathlib import Path
p = Path("/vllm-workspace/vllm-ascend/vllm_ascend/compilation/acl_graph.py")
s = p.read_text()
anchor = "            entry.aclgraph = aclgraph\n"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + '            _codex_trace("CAPTURE", self, entry)\n')
anchor = '        logger.info_once("ACL graph replay is active (logged once).")'
assert s.count(anchor) == 1
s = s.replace(anchor, '        _codex_trace("REPLAY", self, entry)\n' + anchor)
s += """
_codex_seen = set()
def _codex_trace(event, wrapper, entry):
    from vllm_omni.platforms.npu.attention.static_shape_decode import current_capacity
    import os
    capacity = current_capacity()
    stage = getattr(wrapper.vllm_config.model_config, "model_stage", None)
    key = (event, str(stage), str(entry.batch_descriptor), capacity)
    if key not in _codex_seen:
        _codex_seen.add(key)
        print("CODEX_ACL", os.getpid(), key, flush=True)
"""
p.write_text(s)
site = Path("/tmp/omni-test-site/vllm_omni_test-0.0.dist-info")
site.mkdir(parents=True, exist_ok=True)
(site/"METADATA").write_text("Metadata-Version: 2.1\nName: vllm-omni-test\nVersion: 0.0\n")
(site/"entry_points.txt").write_text("[vllm.general_plugins]\nvllm_omni_register_models = vllm_omni.engine.arg_utils:register_omni_models_to_vllm\n")
Path("/tmp/turn.yaml").write_text("""base_config: /src/vllm_omni/deploy/minicpmo_4_5.yaml
session_mode: turn
platforms:
  npu:
    stages:
      - stage_id: 0
        devices: "0"
        max_num_seqs: 2
        max_model_len: 8192
        gpu_memory_utilization: 0.50
      - stage_id: 1
        devices: "0"
        max_num_seqs: 2
        gpu_memory_utilization: 0.25
      - stage_id: 2
        devices: "0"
        max_num_seqs: 2
        gpu_memory_utilization: 0.20
""")
