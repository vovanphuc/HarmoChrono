# Contributing to HarmoChrono

Bug reports, measurements from your own hardware, integrations and documentation fixes are all welcome. Most of them need no GPU.

## Ask or report

- Questions and ideas go to [Discussions](https://github.com/vovanphuc/HarmoChrono/discussions).
- Bugs go to [Issues](https://github.com/vovanphuc/HarmoChrono/issues/new/choose). Say which tool you used, your operating system and your graphics card. For the Chrome extension, include the line from **Settings → Device → Benchmark**.
- Do not attach private recordings. A few seconds of audio that you may share publicly is enough.

## Python SDK

```bash
git clone https://github.com/vovanphuc/HarmoChrono.git
cd HarmoChrono
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest tests
```

These tests run without model weights. Tests that need real models are skipped unless `HARMOCHRONO_TEST_V12` points to a local snapshot of the [model repository](https://huggingface.co/VoVanPhuc/HarmoChrono).

## Chrome extension

```bash
cd chrome_extension
npm ci && npm run sync-ort
npm test                 # no browser or weights needed
npm run test:panel       # opens the side panel in Chrome in every language, no weights
npm run test:extension   # loads the extension in Chrome and downloads one model
```

Load the `chrome_extension` folder from `chrome://extensions` with **Developer mode** on. The [extension guide](chrome_extension/README.md) covers local models and packaging.

## Pull requests

- Keep each pull request to one topic and add a test that fails without the change.
- For changes that affect sound or speed, include the numbers before and after, the command you ran and your hardware.
- Do not commit model weights or recordings. Weights live on Hugging Face.
- Contributions to this repository are released under [Apache 2.0](LICENSE). The pretrained weights have [their own license](WEIGHTS_LICENSE.md).

Issues labeled [good first issue](https://github.com/vovanphuc/HarmoChrono/labels/good%20first%20issue) are small and self-contained.
