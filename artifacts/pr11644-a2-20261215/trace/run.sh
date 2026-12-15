#!/bin/bash
set -euo pipefail
B=/tmp/codex-pr11644-trace-20261215
D=/tmp/codex-pr11644-f7afa3ed
C=codex-pr11644-trace-20261215
mkdir -p "$B/src"
test "$(git -C "$D/omni" rev-parse HEAD)" = f7afa3edafc086833191f91f287f76a124ce18d2
git -C "$D/omni" archive HEAD | tar -x -C "$B/src"
python3 "$B/instrument.py"
docker run -d --name "$C" --runtime=ascend -e ASCEND_VISIBLE_DEVICES=7 --shm-size=16g -v "$B/src:/src:ro" -v /data/models/MiniCPM-o-4_5:/data/models/MiniCPM-o-4_5:ro quay.io/atlas-ci/vllm-ascend:v0.34.0 sleep infinity
trap 'docker rm -f "$C" >/dev/null 2>&1 || true' EXIT
docker cp "$D/release_acl_graph.py" "$C":/vllm-workspace/vllm-ascend/vllm_ascend/compilation/acl_graph.py
docker cp "$D/prep.py" "$C":/tmp/prep.py
docker exec "$C" python /tmp/prep.py
docker cp "$D/turn.yaml" "$C":/tmp/turn.yaml
docker cp "$D/request-artifacts.py" "$C":/tmp/request.py
docker exec "$C" bash -lc 'python -m pip install aenum==3.1.16 prettytable omegaconf janus numpy==1.26.4 ml_dtypes==0.5.1 onnx==1.17.0 onnxruntime hyperpyyaml > /tmp/install.log 2>&1 && python -m pip install --no-deps diffusers==0.42.1 accelerate==1.13.0 s3tokenizer==0.3.0 step-audio2==1.0.0 >> /tmp/install.log 2>&1'
docker exec -d "$C" bash -lc 'export PYTHONPATH=/tmp/omni-test-site:/src:$PYTHONPATH HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=1; python -m vllm_omni.entrypoints.cli.main serve /data/models/MiniCPM-o-4_5 --omni --init-timeout 1800 --stage-init-timeout 900 --deploy-config /tmp/turn.yaml --trust-remote-code --host 127.0.0.1 --port 18080 > /tmp/serve.log 2>&1; echo $? > /tmp/serve.rc'
docker exec "$C" bash -lc 'python /tmp/request.py > /tmp/request.log 2>&1'
docker exec "$C" bash -lc 'grep -E "CODEX_STAGE_" /tmp/serve.log' > "$B/stage-trace.log"
docker cp "$C":/tmp/request.log "$B/request.log"
for i in 0 1; do docker cp "$C":/tmp/response$i.json "$B/response$i.json"; done
echo TRACE_COMPLETE
