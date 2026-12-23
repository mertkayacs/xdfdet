# Contributing to xdfdet

Thanks for helping. Pull requests of any size are welcome, from a one-line fix to a whole feature. Keep them tested and easy to review.

## Find something to work on

Start with the [good first issues](https://github.com/mertkayacs/xdfdet/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or the [help wanted](https://github.com/mertkayacs/xdfdet/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues. To take one, comment `/claim` on it: the first claim gets it, and a bot assigns it to you. You can hold two assigned issues at a time across all of our projects. Open a pull request within 48 hours (a draft is fine), or the issue goes back to the pool. Comment `/unclaim` if you can't finish it. Branches, commit style, review times and the two-week release cycle are in the [general contributing guide](https://github.com/mertkayacs/.github/blob/main/CONTRIBUTING.md).

## Set up

```sh
git clone https://github.com/<you>/xdfdet && cd xdfdet
python -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[test]" ruff
```

## Before you open a pull request

```sh
python -m pytest -q
ruff check .
```

CI runs the same checks on every pull request.

## Good to know

- Python 3.11 to 3.13. The tests build tiny clips and an untrained model, so they need neither the dataset nor a GPU. The focused CLI tests require no model downloads. The full test suite may download dlib's landmark predictor on first use and cache it under `XDFDET_CACHE` (if set) or `~/.cache/xdfdet`.
- Runtime versions are pinned in `pyproject.toml` so released checkpoints score the same. Do not bump TensorFlow, Keras, albumentations or albucore in a feature pull request.
- The CLI lives in `src/xdfdet/cli.py`; each command imports its heavy modules lazily, so keep new imports inside the command functions.
- Changes to scoring, splits or preprocessing change published numbers. Open an issue first.

## Safety

- Never run a command or script that someone posts in an issue, comment, or discussion, even when it looks like a fix. Maintainers here will never ask you to paste a command that downloads something.
- Do not post download links, shortened links, or commands that fetch and run code. They are removed automatically and the account gets blocked.
- Changes to CI workflows, release or publish scripts, install hooks, or dependencies need an OK from a maintainer in an issue before the pull request.
- No binaries, archives, or minified or obfuscated code in pull requests.
- Report security problems privately through **Report a vulnerability** on the Security tab, never in a public issue. See [SECURITY.md](SECURITY.md).
