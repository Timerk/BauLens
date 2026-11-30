# Contributing to BauLens

Start a branch from `main` using `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>`,
`ci/<short-name>`, or `chore/<short-name>`. Keep commits focused and use [Conventional Commits](https://www.conventionalcommits.org/),
for example `feat: verify dataset archives`. Open a pull request to `main`, link the issue it
addresses, and record what you tested. `main` is protected: pull requests are squash-merged,
and the `lint`, `typecheck`, `test`, and `smoke` checks must pass before merge. CI also builds
both Docker images in the `docker` job.

## Local checks

Run `uv sync --locked` (or `make setup`) followed by `make all` or the equivalent commands in
[README.md](README.md#tests-and-checks). `make demo` builds and starts the Compose `demo` profile. Run `uv run --locked pre-commit install` to enable the
repository's Git hooks, or run `uv run --locked pre-commit run --all-files` on demand. Use
`uv lock` after an intentional dependency change and commit the updated `uv.lock`.

## Model releases

The archives are deterministic, so their hashes are known before upload. The manifest with the
real hashes is merged first and the tag points at that commit. In PowerShell:

```powershell
$tag = 'v0.1.0'
$out = "dist/models/$tag"
# 1. Pack the trained generations and generate the release manifest.
uv run --locked baulens models pack --module all --out $out --write-manifest $tag
# 2. Commit "$out/models.yaml" as configs/models.yaml in a PR and merge it.
# 3. Tag the merge commit on main and upload exactly the files from step 1.
git switch main; git pull --ff-only origin main
git tag -a $tag -m "BauLens $tag"; git push origin "refs/tags/$tag"
gh release create $tag --verify-tag --title $tag --generate-notes `
  "$out/baulens-strength.zip" "$out/baulens-cracks.zip" `
  "$out/baulens-strength.json" "$out/baulens-cracks.json" "$out/SHA256SUMS"
# 4. Verify from a fresh checkout of the tag.
git worktree add --detach "../BauLens-$tag" $tag
Push-Location "../BauLens-$tag"; uv sync --locked
uv run --locked baulens models fetch --module all --tag $tag; Pop-Location
```

The strength sidecar does not record a split checksum or creation timestamp, so the bundle JSON
stores `split_checksum` and `created_at` as `null`. Strength uses a grouped holdout by concrete
mix design.

## Pipeline conventions

- Keep module defaults in `configs/<module>.yaml` and small offline variants in
  `configs/smoke/<module>.yaml`. Add fields to the corresponding Pydantic model in
  `src/baulens/config.py`. Load settings with `load_config(path, Model)` and resolve paths
  relative to the checkout with `project_path(path)`.
- Expose typed `train(config)` and `evaluate(config)` functions from the relevant module
  package. Keep `src/baulens/cli.py` focused on parsing arguments, loading settings, calling
  those functions, and presenting results or errors. Apply the same pattern to report
  generation, model comparison, and ONNX export.
- Read the seed from the run config and call `seed_everything(config.seed)` before a
  training run. Pass the same seed to components that take their own random state.
- Write run outputs under `artifacts/<module>/` and commit selected small figures under
  `docs/figures/<module>/`. Keep raw datasets, model weights, and generated reports local.
- Use `baulens.data.concrete.load_concrete` for the UCI workbook and the attributed CSV
  fixture. The originals for the image dataset and the `tiny_crack_images` pytest fixture
  share the `Positive/` and `Negative/` directory layout.
- Keep smoke tests on CPU. Use fixtures for data and replace HTTP or LLM calls with local
  test doubles. Mark expensive tests with `slow`.
