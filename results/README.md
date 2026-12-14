# HyperMLA Experiment Results Directory

Recommended naming convention for each experiment run:

```text
results/<date>_<gpu>_<gitsha>_<task>/
  ├── env.json                # Hardware, driver, CUDA, PyTorch, CUTLASS, Git SHA
  ├── results.json            # Machine-readable benchmark records
  ├── results.csv             # Tabular benchmark records
  ├── summary.md              # Human-readable Markdown summary
  ├── asm/
  │   ├── resource_summary.txt
  │   └── sass_inst_summary.txt
  └── ncu/
      └── *_metrics.csv
```

Large binary artifacts (`*.ncu-rep`, `*.nsys-rep`, `*.sqlite`, `*.cubin`, `*.ptx`, `*.sass`) are ignored by `.gitignore` to keep the repository lightweight while structured JSON/CSV/Markdown summaries can be tracked or archived cleanly.
