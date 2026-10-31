# Third-party notices

Myst's model implementation is original. It uses standard transformer components and a Llama-compatible tensor layout for tooling interoperability. No pretrained third-party weights are included.

Runtime/build dependencies include PyTorch, FastAPI, Uvicorn, Pydantic, safetensors, tokenizers, NumPy, psutil, React, Vite, lucide-react, react-markdown and remark-gfm. Optional paths use Hugging Face Transformers, PEFT, bitsandbytes, flash-attn, Unsloth, pywebview and PyInstaller. Each retains its own license; review the installed distributions before redistribution.

The starter data pipeline can collect from public GitHub repositories and OpenAI GSM8K. Collection requires explicit license acceptance. GSM8K is MIT-licensed; its license text is saved during preparation. Repository-level SPDX detection for code is not a per-file legal audit. Preserve copyright notices and comply with each source license.
