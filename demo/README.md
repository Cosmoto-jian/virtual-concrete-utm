# 虚拟混凝土试验机动态演示

Standalone Chinese-primary HTML showcase for the virtual UTM.

## Open

```bash
# Recommended (allows fetch of yehMixPredictor.json)
python3 -m http.server 8765 --directory demo
# → http://localhost:8765/
```

Or open `index.html` directly. If `file://` blocks fetch, the page falls back to the embedded Ridge mix→f_c model.

## Honesty / scope

- Mix-proportion mode predicts **scalar** compressive strength `f_c` from UCI Yeh inputs + age, then parameterizes a simplified Guo-like analytical virtual test.
- Held-out metrics are shown in the UI (this demo’s exported compact RF / Ridge on the seed-20261221 group-by-input split).
- This page does **not** claim CAS Zone 1 ranking, nor that the virtual machine reproduces a real testing machine across arbitrary mixes.
- Frozen Meso-PINN weights are **not** modified by this demo.

## Files

| File | Role |
| --- | --- |
| `index.html` | Page shell |
| `demo.css` | Industrial lab styling |
| `demo.js` | Canvas machine + charts + physics |
| `yehMixPredictor.json` | Compact RF + Ridge export |
| `yehMixPredictor.ridge.json` | Ridge-only slim export |
