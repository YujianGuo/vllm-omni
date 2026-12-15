# PR 11644 A2 verification

Candidate: `f7afa3edafc086833191f91f287f76a124ce18d2`

Hardware: one Ascend 910B3, 64 GiB. CANN 9.3.0, HDK 25.5.1, Python 3.12.13, torch 2.10.0+cpu, torch-npu 2.10.0.post7. vLLM 0.34.0+empty at `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. vLLM-Ascend at `19c063b5471f90e158e163d27c2e0cc54af1700e`, with its ACL wrapper replaced by the unmodified file from release commit `95e7e63a2f263febbad585421fc99c5f0003ebad`. The serving run adds logging to this wrapper using prepare.py.

MiniCPM-o 4.5 local checkpoint. The config download metadata identifies `fb09628e98b1f55d8d5b863e0eccfcdd11bff499`. SHA256 of config.json: `b0c03cf9f0cfc1178ade50e4ba62727ca7a77aa6a6a71eda6668d8f289e96c1d`; model.safetensors.index.json: `e578de05a95804bb15237a6fd7c236414e0160cd76751da82c9f7f0d134596e7`.

## Real NPU wrapper probe

With the release ACL wrapper installed, run `PYTHONPATH=/src:$PYTHONPATH python probe.py` against the candidate checkout. The probe constructs a PIECEWISE forward context and wrapper configuration. It captures and replays real NPU tensor operations with capacity unset. The constructed Talker K-step case verifies eager fallback without a new graph entry. See probe-release.log. This probe does not run the full model.

## MiniCPM-o serving smoke test

Use the candidate checkout at /src and the checkpoint at /data/models/MiniCPM-o-4_5. Install step-audio2 1.0.0, s3tokenizer 0.3.0, diffusers 0.42.1, accelerate 1.13.0, onnx 1.17.0 and the project's required Python dependencies. prepare.py creates the test plugin metadata and adds logging to the installed release wrapper. Use the supplied turn.yaml after preparation.

```bash
export PYTHONPATH=/tmp/omni-test-site:/src:$PYTHONPATH
export HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=1
python -m vllm_omni.entrypoints.cli.main serve /data/models/MiniCPM-o-4_5 --omni --init-timeout 1800 --stage-init-timeout 900 --deploy-config turn.yaml --trust-remote-code --host 127.0.0.1 --port 18080
python request.py
```

The request script sends the exact text prompt and saves each full response. Both responses returned HTTP 200 and contained a decodable mono 24 kHz WAV with 142080 frames. output0.wav and output1.wav are decoded from the respective responses. Stage 1 K-step was disabled for turn mode. The WAVs differ. This run logged graph capture, but did not log non-static stock ACL wrapper capture or replay. The direct probe supplies that evidence. No quality or performance equivalence is claimed.

## Request-correlated stage trace

A second run used the same candidate and environment with logging-only instrumentation in `vllm_omni/engine/orchestrator.py`. The original PR head was unchanged. The source additions are recorded in [instrument.py](trace/instrument.py), and [run.sh](trace/run.sh) records the server-side procedure and local prerequisites.

[Stage trace](trace/stage-trace.log) records terminal outputs for stages 0, 1 and 2 for both requests. The request ID prefix in each trace line matches the corresponding response ID. Both responses have `finish_reason: stop` and contain text and audio. See [response 1](trace/response0.json), [response 2](trace/response1.json) and [request log](trace/request.log). The decoded audio SHA256 values match output0.wav and output1.wav above respectively.

The serving run uses turn mode with Stage 1 K-step disabled. It does not demonstrate the K-step model path or non-static stock capture within model serving. Those boundaries remain as described above.

[Host inventory](host-inventory.txt) identifies the server as Huawei Atlas 800T A2.
