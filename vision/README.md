# Experimental Q45 image input

This branch adds native Pixtral image embeddings to the two-Spark Q45 engine. Text-only remains the installation default. The user-facing model ID stays `NemoChonk-Flash-422B-A24B-Preview`. Use one deployment at a time.

## Setup

Follow the [two-Spark setup](../README.md#install-on-the-head) in a separate checkout. In addition to the normal requirements, both hosts need the CUDA 13 cuBLAS runtime. The head needs a persistent systemd user manager and Pillow with JPEG and WebP support in /usr/bin/python3. Synthetic tests use the DejaVu Sans Bold font. Configure the link and a private API address in local.sh. On headless systems check `loginctl show-user "$USER" -p Linger` on the head. If the user manager stops at logout, the gateway can disappear while the GPU containers remain running. To keep user services available after logout, enable lingering with `loginctl enable-linger "$USER"` if appropriate for the account. This affects all of that user's services. The Q45 launcher still starts the model manually.

Add these settings before running preparation.

```bash
Q45_VISION=1
Q45_CACHE_MIB=2048
```

With the previous server stopped and the GPUs free, run on the head

```bash
./prepare.sh
./start.sh
source ./config.sh
curl -fsS "http://$API_HOST:$PORT/health"
curl -fsS "http://$API_HOST:$PORT/vision/status"
journalctl --user -u 'nemo-q45-vision-*' -n 12 --no-pager
```

The source is shard 13 of [Mistral’s original model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/bc99044e7a0f40f04f349437a65aa4d4677124fc). The packer verifies SHA-256, tensor shapes and BF16 type before writing 276 tensors in execution order. Allow room for the source if absent, 3.16 GiB of packed files on the head, 1.64 GiB on the worker and up to 1 GiB of disposable embeddings on the head. Preserve the source snapshot. Changing Q45_VISION requires preparation in a managed checkout. Deployments with external manifests use their own prebuilt binaries.

Use `./q45.sh status` and `./q45.sh stop` from the active checkout. Stop before switching to another checkout. If vision reports unhealthy, check both GPU processes, the SSH link, available memory and the user journal. Stop and start the pair to recover. The original checkout can be started after stopping this one.

## Client contract

Enable image input only for clients targeting this build. Use OpenAI chat completions with text and inline base64 image_url parts in a user message. The gateway rejects remote URLs, private embedding references and animated images. It supports streaming and non-streaming replies. For example, with config.sh sourced and a local screenshot.png

```bash
python3 - "$API_HOST" "$PORT" screenshot.png <<'PY'
import base64, json, pathlib, sys, urllib.request
host, port, file = sys.argv[1:]
url = "data:image/png;base64," + base64.b64encode(pathlib.Path(file).read_bytes()).decode()
parts = [{"type":"image_url","image_url":{"url":url}}, {"type":"text","text":"Read the main heading."}]
payload = {"model":"NemoChonk-Flash-422B-A24B-Preview","messages":[{"role":"user","content":parts}],
           "enable_thinking":False,"max_tokens":128}
req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                             headers={"Content-Type":"application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
PY
```

- PNG, JPEG and WebP stills up to 12 megapixels. The longest side is capped at 896 px, or 224 px for an entirely flat color. Dimensions round up to multiples of 28. Crop small text when needed. Each image consumes up to 1,056 prompt tokens including row markers.
- Request limits include a 64 MiB JSON body with Content-Length, a 15 MiB rendered body, the slot context and the 1 GiB image working set. There is no hard 50-image count. Reliability can suffer when many images look alike. Prefer distinct images interleaved with their turns.
- The API is unauthenticated. Keep it on a trusted LAN. The gateway uses port 8888 by default and the native backend binds to 127.0.0.1 on port 18888. Do not expose the backend.
- Treat runtime/vision-cache as sensitive. It contains projected image features on disk, with private permissions. Cached entries are shared across requests, keyed by encoder grid and normalized RGB bytes with a fast lookup for repeat files, evicted by recency and cleared on gateway startup. Leave the counter intact. Never edit embeddings or the counter while the model runs.

## Implementation and memory

One resident CUDA process per host computes 15 Pixtral blocks. The head sends BF16 activations over the worker SSH connection and receives projected rows. The CUDA implementation stages one weight matrix at a time and tiles attention. Encoding runs serially to bound memory. The released configuration admits four generation requests. The [experimental profiles](../benchmarks/q45-eight/README.md) admit eight. A new image may have to wait behind other encodes.

The Zig patch preserves image identity in the prefix cache using per-image IDs. It replaces the image-token embedding on rank 0 before the existing TP sum and keeps private IDs out of vocabulary lookups and speculative copy drafts. The engine keeps the original 10 GiB planning reserve with four 1M slots or the experimental eight-slot profile. The launcher adds 1,792 MiB per host to the planning check. Both watchdogs stay in effect. The encoder exits if it observes 6 GiB or less available during its checks.

Implementation references include [Mistral Common image preprocessing](https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/image.py), [vLLM Pixtral](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/pixtral.py) and [Alexbob0 Q45](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0/q45). See [measured results and validation commands](../benchmarks/q45-vision/README.md).
