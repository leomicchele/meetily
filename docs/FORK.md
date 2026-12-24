# Personal Fork Guide

This is Leandro's personal fork of [Zackriya-Solutions/meetily](https://github.com/Zackriya-Solutions/meetily). The fork is public: never commit recordings, transcripts, credentials or machine-specific data.

## Branches and remotes

| Name | Purpose |
| --- | --- |
| `upstream` | Original project. Fetch only; pushing is disabled |
| `origin` | This fork, `leomicchele/meetily` |
| `main` | Exact mirror of `upstream/main`. Never commit here |
| `personal` | Daily branch: upstream plus the changes below |

Start work from `personal`, not `devtest`. Use a short-lived branch for large changes and merge it back. To contribute upstream, branch from `upstream/devtest`, bring only the relevant commits, and follow [CONTRIBUTING.md](../CONTRIBUTING.md).

## What `personal` adds

- Windows build fixes: whisper-rs 0.16 and the ONNX Runtime download from NuGet.
- Cohere Transcribe 2 as an optional engine. It runs in the separate `transcribe-helper` process because it and whisper-rs link different copies of ggml. Do not merge them into one binary.
- A development-only reload when Next.js serves a truncated chunk at startup.
- The launcher `scripts/meetily-cuda-dev.cmd`.

## Updating from upstream

Update only when asked. Close Meetily and start with a clean working tree.

```bash
git fetch upstream
git log --oneline main..upstream/main   # review what is new
git switch main
git merge --ff-only upstream/main
git push origin main
git switch personal
git merge main
```

Merge instead of rebasing, because `personal` is published. When resolving conflicts:

- If upstream fixed one of the Windows problems, prefer its version and drop ours.
- For `Cargo.lock`, take the version from `main`, then run `cargo metadata --format-version 1 > /dev/null` to add our dependencies back.
- Keep the language preference independent of the selected engine. Deriving it from the engine changes recordings in progress.

Then check the result before pushing `personal`:

1. In `frontend/`: `pnpm install --frozen-lockfile`, `bun test tests` and `npx tsc --noEmit`.
2. In `frontend/src-tauri/`: `cargo test --lib`, with `LIBCLANG_PATH` set and `ORT_DYLIB_PATH` pointing to `binaries/onnxruntime/onnxruntime.dll`. `test_calculate_buffer_timeout_bluetooth` already fails upstream because of rounding.
3. Rebuild and stage `transcribe-helper` if its folder or dependencies changed. See [BUILDING.md](BUILDING.md#optional-cohere-transcribe-2-engine). The executable is not in Git.
4. Start the app with the launcher and make a short recording.

## Commits

This clone signs commits with the GitHub noreply address through its local Git configuration. In a new clone, set `user.email` before the first commit, because the global configuration may hold a work address.
