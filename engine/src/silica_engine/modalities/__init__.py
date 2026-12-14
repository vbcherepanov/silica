"""Non-text modalities: embeddings, reranking, vision chat, speech to text, text to speech.

This package is imported by the base engine, so nothing here may import an optional library
(mlx-vlm, mlx-audio) at module level; the handlers import them when their model loads.
"""
