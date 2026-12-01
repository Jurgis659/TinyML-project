# Offline experiment explorer

Open `index.html` in a browser. All numeric results and image previews are embedded. Use the component-study, gradient-check, latency, function-fit, Qwen-Image and scaling tabs to explore verified evidence. The scaling tab keeps measurements from each allocation together.

From the repository root, regenerate the page with:

```sh
python docs/demo/build.py
```

The builder reads the VC preflight, the B200 scaling measurements, and study records in `benchmarks/results/proposal-study`. To build from other audited directories, pass one `--data DIRECTORY` per directory. To include four matched Qwen checkpoint sets, append `--qwen-runs FA2_DIR SPARSE_FA4_DIR PISA_FA4_DIR VC_DIR`. Each directory must contain the original full-resolution samples, target, loss log and results JSON. The existing Qwen summary validator checks the noise schedule, training settings, image hashes and pixel metrics before any preview is embedded. Rebuilding uses the project Python environment. Viewing the HTML file requires only a browser.

## Live computation and walkthrough

Choose **Run a forward pass** and click **Compute forward pass**. JavaScript groups 256 keys by their values, computes residual scales and E4M3 rounding, applies ExpCast, restores each tile mean, and normalizes the output for the selected query. It checks all 64 channels against a seeded PyTorch FP64 result. The browser uses CPU arithmetic. The other tabs analyze the recorded training and GPU benchmarks. For the full GPU study, follow the project reproduction commands with the appropriate GPU environment.

The captioned private [walkthrough video](walkthrough.mp4) records the real local interface and its measured outputs. Rebuild it after regenerating the page. Supply the path to an installed Chromium browser or use the Playwright browser installation. On macOS, append `--voice Samantha` for offline synthesized narration.

```sh
uv run --isolated --no-project --with playwright --with pillow --with imageio-ffmpeg \
    python docs/demo/record_walkthrough.py --chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --voice Samantha
```
