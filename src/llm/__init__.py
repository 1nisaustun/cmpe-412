"""Zero-shot and few-shot email routing with a local LLM served by Ollama."""

from .classifier import predict

__all__ = ["predict"]
