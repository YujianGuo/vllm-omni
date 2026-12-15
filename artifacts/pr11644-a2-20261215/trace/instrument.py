
from pathlib import Path
p=Path("/tmp/codex-pr11644-trace-20261215/src/vllm_omni/engine/orchestrator.py")
s=p.read_text()
a="        finished = output.finished\n        submit_ts = req_state.stage_submit_ts.get(stage_id)"
assert s.count(a)==1
s=s.replace(a, '        finished = output.finished\n        if finished:\n            print("CODEX_STAGE_FINISH", req_id, stage_id, flush=True)\n        submit_ts = req_state.stage_submit_ts.get(stage_id)')
a="        self._emit_tx_edge(\n            from_stage=source_stage_id,"
assert s.count(a)==1
s=s.replace(a, '        print("CODEX_STAGE_HANDOFF", req_id, source_stage_id, receiver_stage_id, flush=True)\n'+a)
p.write_text(s)
