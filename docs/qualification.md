# Qualification

`MODEL=<dir> tools/qualify.sh [report.md]` writes a report for the machine it runs on, as one Markdown file.

- It starts `./serve.sh`, runs the checks and the measurements, and stops the server.
- It takes about 20 minutes after the server is up.
- The report names the hardware and software.
- It holds no host name, user, path, address or serial number.
- Exit status 0 means every check passed.

## Checks

| check | passes when |
|---|---|
| answer | A chat request comes back with text. |
| tool calls | `tools/tool-call-check.py` passes. |
| NLL | The served model's mean NLL is within 0.01 nats a token of the reference's (`QUALIFY_NLL_TOL`). |
| prefix cache | The same 35,000-token prompt, sent twice, is read from the cache the second time. |
| first token | A plain request begins its reply with the token the same prompt gets when its last prompt logprob is read (`tools/first-token-check.py`). |

Why that last check is there is in [The first-token check](#the-first-token-check).

## Measured

- Decode on Japanese prose: four prompts, 1,024 tokens each, the median.
- Decode on six other kinds of text (`tools/bench.py --other-text`).
- The prefill of a 35,000-token prompt of random token ids, twice with different ids.
- The time until the server is up, and the hot expert slots at the first lend.

`tools/bench.py` measures the same against a running server.
`tools/bench.py --prefill-only --lengths 131072,524288,1000000` measures longer prompts; it takes about an hour.

## The first-token check

The two ways of asking one prompt differ in where the late layers read: a request that wants a prompt logprob makes SGLang run every row of the prefill, and a plain request runs the bounded tail of it that SGLang replays from them.
On 2026-12-01 the state of that tail was wrong on this stack, and the checks above passed anyway.
The NLL is read with prompt logprobs, so it scored a model whose replies made no sense; the answer and tool-call checks use prompts of a few hundred tokens; the cache check reads timings and token counts and no text; the decode bench measures a rate.
Replies to fresh prompts of about 1,000 tokens or more could start mid-word, in another language, or on another topic.
`tools/first-token-check.py` sends ten fresh prompts, from under the length where the replay begins to matter to about 35,000 tokens, both ways, and compares the first token of each reply, allowing a near tie between two openings.
The deployment's own sweep of this failure (chat requests that must come back `OK`, nine prompt lengths, four each) scored 0 of 32 at prompts of 1,000 tokens and longer before the fix and 36 of 36 across all nine after.
The cause was not the replay but the b12x GEMM in the lend window (05yuki/yuzuri#1, fixed in the pinned Yuzuri), and `serve.sh` runs with the replay on again since 2026-12-18; this check is what notices if the late layers' tail ever goes wrong again ([README](../README.md#the-replay-bug-of-2026-12-01)).

## The NLL

The served model is scored against the checkpoint's own reference implementation.

- The reference is DeepSeek's `inference/model.py`, run one layer at a time on one 16 GB GPU (`tools/ref-nll.py`).
- Both score the same 24 pieces of 480 tokens, teacher-forced.
- The pieces come from two public-domain texts in `tools/nll-text/`, one Japanese and one English.
- `tools/nll-ref-1017.json` holds the reference's scores on an RTX 5070 Ti; its mean is 0.7185.
- `QUALIFY_REF=<file>` compares against a reference run on this machine instead.
- `tools/nll-ref-1214.json` is DeepSeek-V4.1-Flash-1214's, run on an RTX PRO 6000 (mean 0.6949): serve 1214 with `QUALIFY_REF=tools/nll-ref-1214.json`, since 1017's reference does not apply to 1214's weights ([report](../reports/2026-12-14-rtx-pro-6000-1214.md)).
- Launches of one build differ by about 0.002.
- The texts are well known, so the model predicts them closely and the NLL is low.
- The NLL compares the two implementations on the same tokens; it does not measure the model.

To repeat it by hand:

```
python tools/ref-nll.py <checkpoint dir> ref.json      # about 4 minutes on one 16 GB GPU, no server
MODEL=<checkpoint dir> ./serve.sh --background
python tools/nll.py score <checkpoint dir> served.json
python tools/nll.py compare ref.json served.json
```

## Reports

The reports of the test machine and of this fork's 96 GB host are in [reports/](../reports/).
Reports from other GPUs, CPUs and drives are welcome as an issue or a pull request.

## Tests

The CI job "patches apply" runs on each push and once a week, without a GPU.

- Every patch applies to its pinned commit.
- The pinned Yuzuri commit exists.
- The llama.cpp MMQ sources are fetched, patched and checked byte for byte.
- `tools/test_sm89_dispatch.py` checks the SM89 dispatch on the CPU.
- Every script parses.

| test | needs | where it runs |
|---|---|---|
| `tools/test_sm89_dispatch.py` | the patched SGLang tree | CI |
| `tools/dsv4-o-fp8-qdq-test.py` | a GPU | `setup.sh`, on the machine it builds |
| `tools/e4m3-emulation-test.py` | torch | by hand |
| `tools/sm89-attention-test.py` | an SM89 GPU | by hand |
| `tools/dsv41-encoding-check.py` | the checkpoint's `encoding/` and tokenizer | by hand |
