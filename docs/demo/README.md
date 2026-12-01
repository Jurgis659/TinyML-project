# Offline experiment explorer

Open `index.html` in a browser. All numeric results and image previews are embedded. Use the component-study, gradient-check, latency, function-fit, Qwen-Image and scaling tabs to explore verified evidence. The scaling tab keeps measurements from each allocation together.

From the repository root, regenerate the page with:

```sh
python docs/demo/build.py
```

The builder reads the VC preflight, the B200 scaling measurements, and study records in `benchmarks/results/proposal-study`. To build from other audited directories, pass one `--data DIRECTORY` per directory. To include four matched Qwen checkpoint sets, append `--qwen-runs FA2_DIR SPARSE_FA4_DIR PISA_FA4_DIR VC_DIR`. Each directory must contain the original full-resolution samples, target, loss log and results JSON. The existing Qwen summary validator checks the noise schedule, training settings, image hashes and pixel metrics before any preview is embedded. Rebuilding uses the project Python environment. Viewing the HTML file requires only a browser.
