# Build Your Own AI — Monorepo

59 "build your own AI" projects, from @suraj_sharma14's masterlist.
Each subfolder is a self-contained, runnable implementation.

## Layout
| # | Folder | Build |
|---|--------|-------|
| 1 | 01-llm-from-scratch | nanoGPT-style LM, train on tiny corpus |
| 2 | 02-bpe-tokenizer | BPE tokenizer from scratch |
| 3 | 03-transformer-pytorch | Multi-head attention + FFN from scratch |
| 4 | 04-gpt2-small | GPT-2 small (124M-ish) training config |
| 5 | 05-embedding-model | Word2Vec-style embeddings |
| 6 | 06-vector-database | Brute-force + HNSW-ish vector DB |
| 7 | 07-rag-pipeline | Retrieval-Augmented Generation |
| 8 | 08-semantic-search | Embeddings -> top-k semantic search |
| 9 | 09-ai-agent-framework | Tool-using agent loop |
| 10| 10-coding-agent | Code-exec agent (Claude Code-style) |
| 11| 11-mcp-server | Model Context Protocol server |
| 12| 12-mcp-client | MCP client |
| 13| 13-tool-calling-layer | Tool dispatcher / router |
| 14| 14-agent-memory | Episodic + semantic memory |
| 15| 15-multiagent-orchestrator | Coordinator/worker agents |
| 16| 16-browser-agent | Playwright browser agent |
| 17| 17-computer-use-agent | Screenshot->action computer use |
| 18| 18-deep-research-agent | Recursive search + write |
| 19| 19-eval-harness | Accuracy/rouge/perplexity metrics |
| 20| 20-llm-judge | LLM-as-judge scoring |
| 21| 21-benchmark | Benchmark runner |
| 22| 22-rl-environment | Gym-style environment API |
| 23| 23-reward-model | Reward model head + training |
| 24| 24-rlhf-pipeline | PPO-style RLHF scaffold |
| 25| 25-dpo-trainer | DPO loss + trainer |
| 26| 26-lora-finetune | LoRA layers + fine-tune script |
| 27| 27-quantization | INT8/INT4 quantizer |
| 28| 28-inference-engine | llama.cpp-style matmul inference |
| 29| 29-kv-cache | KV cache for autoregressive gen |
| 30| 30-batching-server | vLLM-style continuous batching |
| 31| 31-speculative-decoding | Draft + verify |
| 32| 32-mixture-of-experts | MoE layer |
| 33| 33-distillation | Student-teacher distillation |
| 34| 34-llm-router | Route queries across models |
| 35| 35-ai-gateway | Rate limits / fallback / cost |
| 36| 36-prompt-caching | Cache by prompt hash |
| 37| 37-guardrails | Input/output safety filters |
| 38| 38-prompt-injection-detector | Injection classifier |
| 39| 39-redteam | Adversarial attack toolkit |
| 40| 40-observability-dashboard | Analytics dashboard (Streamlit) |
| 41| 41-agent-tracing | Span tracing |
| 42| 42-synthetic-data | Data generator |
| 43| 43-data-labeling | Labeling UI |
| 44| 44-document-parser | PDF -> clean text |
| 45| 45-ocr | OCR (Tesseract wrapper) |
| 46| 46-stt | Speech-to-text (Whisper) |
| 47| 47-tts | Text-to-speech |
| 48| 48-voice-agent | STT->LLM->TTS loop |
| 49| 49-diffusion | DDPM from scratch (MNIST) |
| 50| 50-image-generator | Diffusion / GAN image gen |
| 51| 51-video-captioning | Frame captioning |
| 52| 52-vlm | Vision-language model demo |
| 53| 53-recommendation | Collaborative filtering |
| 54| 54-code-reviewer | AI code review |
| 55| 55-autocomplete | ngram/token autocomplete |
| 56| 56-offline-assistant | Local offline assistant |
| 57| 57-on-device-mobile | Mobile on-device guide |
| 58| 58-app-builder | Prompt->app scaffolding CLI |
| 59| 59-ai-search | Perplexity-style AI search |

## Quickstart
```bash
pip install -r requirements.txt
python 02-bpe-tokenizer/bpe.py
python 06-vector-database/vector_db.py
python 09-ai-agent-framework/agent.py
python 27-quantization/quantize.py
```
Heavy ML (04, 24, 25, 49, 50) need a GPU / long runs — see their READMEs.
