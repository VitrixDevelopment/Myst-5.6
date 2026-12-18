# Third-party notices

Myst's model implementation is original. It uses standard transformer components and a Llama-compatible tensor layout for tooling interoperability. No pretrained third-party weights are included.

Runtime/build dependencies include PyTorch, FastAPI, Uvicorn, Pydantic, safetensors, tokenizers, NumPy, psutil, React, Vite, lucide-react, react-markdown and remark-gfm. Optional paths use Hugging Face Datasets and PyArrow, Transformers, PEFT, bitsandbytes, flash-attn, Unsloth, pywebview and PyInstaller. Each retains its own license; review the installed distributions before redistribution.

The starter data pipeline can collect from public GitHub repositories and OpenAI GSM8K. Collection requires explicit license acceptance. GSM8K is MIT-licensed; its license text is saved during preparation. Repository-level SPDX detection for code is not a per-file legal audit. Preserve copyright notices and comply with each source license.

## FineWeb-Edu (optional streaming data)

No FineWeb-Edu corpus or pretrained FineWeb-Edu weights are bundled in this repository. When the optional streaming recipe is used, it accesses **FineWeb-Edu** by HuggingFaceFW at <https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu>, pinned to the revision recorded in the run manifest. The dataset is licensed under **Open Data Commons Attribution License (ODC-BY) v1.0**: <https://opendatacommons.org/licenses/by/1-0/>. Use is also subject to [Common Crawl's Terms of Use](https://commoncrawl.org/terms-of-use).

Attribution: *FineWeb-Edu: the Finest Collection of Educational Content*, Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, and Thomas Wolf (2024), DOI [10.57967/hf/2497](https://doi.org/10.57967/hf/2497). Preserve this notice and the dataset/source revision notices when distributing models or derivatives as required by the applicable licenses and terms.
