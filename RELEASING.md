# Releasing

Pushing a `v*` tag builds the package and uploads it to PyPI through trusted publishing (no token is
stored anywhere). A successful upload then publishes `server.json` to the MCP registry.

## One-time setup

1. **PyPI.** The `silent-rag` project already exists (0.2.0 to 0.3.1 came from Silent-RAG-Failures).
   On pypi.org: silent-rag → Manage → Publishing → add a GitHub publisher with owner `Srikarmk`,
   repository `silent-rag`, workflow `publish.yml`, environment `pypi`. Then remove the
   Silent-RAG-Failures publisher so only this repository can release.
2. **GitHub.** Settings → Environments → new environment `pypi`. Settings → Pages → Source:
   GitHub Actions.
3. **Marketplace (optional).** Draft the first release on GitHub and tick "Publish this Action to the
   GitHub Marketplace".

## Each release

1. Bump the version in `pyproject.toml`, `src/silent_rag/__init__.py` and both fields of `server.json`
   (CI and the workflows refuse a mismatch), and add a CHANGELOG entry.
2. `uv run pytest`.
3. Commit, then tag and push:

   ```bash
   git tag vX.Y.Z
   git push origin main vX.Y.Z
   ```

4. Move the Action's major tag so `uses: Srikarmk/silent-rag@v1` picks up the release:

   ```bash
   git tag -f v1 vX.Y.Z
   git push -f origin v1
   ```

5. Check the Publish and MCP registry runs, then `pipx run silent-rag==X.Y.Z --version`.

To publish a version that is already on PyPI to the MCP registry by hand:

```bash
gh workflow run registry.yml -f ref=vX.Y.Z
```
