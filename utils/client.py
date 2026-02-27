"""LLM client for inference using LiteLLM Proxy"""

import os
import base64
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional, List, Dict, Any, Union
from urllib.request import urlopen
from openai import OpenAI


@dataclass
class LLMResult:
    """Result from an LLM chat completion including token usage."""
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

# ---------------------------------------------------------------------------
# Lazy-singleton OpenAI client — avoids recreating HTTP connection pools
# on every LLM / embedding call.  Keyed by (base_url, api_key).
# ---------------------------------------------------------------------------
_clients: dict[tuple[str, str], OpenAI] = {}


def _get_client(api_base: str | None, api_key: str | None) -> OpenAI:
    """Return a cached OpenAI client for the given base URL and API key."""
    key = (api_base or "", api_key or "dummy-key")
    if key not in _clients:
        _clients[key] = OpenAI(
            base_url=api_base,
            api_key=api_key or "dummy-key",
        )
    return _clients[key]


def _encode_image(image_path: str) -> str:
    """
    Encode an image file to base64 string.

    Args:
        image_path: Path to the image file

    Returns:
        Base64 encoded string with data URL prefix
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Read and encode the image
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    # Determine MIME type based on file extension
    extension = path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(extension, "image/jpeg")

    return f"data:{mime_type};base64,{encoded}"


def _encode_image_from_url(image_url: str) -> str:
    """
    Download and encode an image from a URL.

    Args:
        image_url: HTTP/HTTPS URL of the image

    Returns:
        Base64 encoded string with data URL prefix
    """
    try:
        # Download the image
        with urlopen(image_url, timeout=10) as response:
            image_data = response.read()

        # Encode to base64
        encoded = base64.b64encode(image_data).decode("utf-8")

        # Try to determine MIME type from URL or content-type header
        mime_type = "image/jpeg"  # default
        if hasattr(response, 'headers'):
            content_type = response.headers.get('Content-Type')
            if content_type and content_type.startswith('image/'):
                mime_type = content_type.split(';')[0]

        # Also try from URL extension
        if not mime_type or mime_type == "image/jpeg":
            guessed_type = mimetypes.guess_type(image_url)[0]
            if guessed_type and guessed_type.startswith('image/'):
                mime_type = guessed_type

        return f"data:{mime_type};base64,{encoded}"

    except Exception as e:
        raise Exception(f"Failed to download image from URL: {str(e)}")


def _prepare_image_url(image: str) -> str:
    """
    Prepare an image for the API - encode local files and download/encode URLs.

    Args:
        image: Either a file path or a URL

    Returns:
        Image as data URL (base64 encoded)
    """
    # If it's already a data URL, return as-is
    if image.startswith("data:"):
        return image

    # If it's a URL, download and encode it
    if image.startswith(("http://", "https://")):
        return _encode_image_from_url(image)

    # Otherwise, treat as local file path
    return _encode_image(image)


def chat_completion(
    model: Optional[str] = None,
    user_prompt: str = "",
    system_prompt: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    images: Optional[Union[str, List[str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    **kwargs: Any
) -> str:
    """
    Send a chat completion request to LLM via LiteLLM Proxy (OpenAI-compatible interface).
    Supports vision models with image inputs.

    Args:
        model: Model name to use. If None, uses LITELLM_MODEL from environment.
               Use the model name as configured in your LiteLLM proxy.
        user_prompt: The user's message/prompt.
        system_prompt: Optional system prompt to set context/behavior.
        history: Optional conversation history as list of message dicts.
                 Each dict should have 'role' and 'content' keys.
                 Example: [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}]
        images: Optional image(s) to include with the prompt. Can be:
                - A single image path or URL (str)
                - A list of image paths/URLs (List[str])
                Supports: local file paths, http/https URLs (downloaded and encoded), and data URLs
                Formats: .jpg, .jpeg, .png, .gif, .webp
                Note: URLs are downloaded and converted to base64 for compatibility with all models
        temperature: Sampling temperature (0.0 to 2.0). Default is 0.7.
        max_tokens: Maximum tokens to generate. If None, uses model default.
        **kwargs: Additional parameters to pass to OpenAI completion API.

    Returns:
        str: The LLM's response text.

    Raises:
        ValueError: If required environment variables are not set.
        FileNotFoundError: If a local image file is not found.
        Exception: If the API call fails.

    Example:
        >>> # Text-only
        >>> response = chat_completion(
        ...     model="anthropic.claude-sonnet",
        ...     user_prompt="What is Python?",
        ...     system_prompt="You are a helpful programming assistant."
        ... )
        >>> print(response)

        >>> # With single image
        >>> response = chat_completion(
        ...     model="anthropic.claude-sonnet",
        ...     user_prompt="What's in this image?",
        ...     images="path/to/image.jpg"
        ... )

        >>> # With multiple images
        >>> response = chat_completion(
        ...     user_prompt="Compare these images",
        ...     images=["image1.jpg", "image2.jpg"]
        ... )
    """
    # Get configuration from settings
    from .settings import get_settings
    s = get_settings()
    api_base = s.litellm_url
    api_key = s.litellm_api_key
    default_model = s.litellm_model

    # Use provided model or fall back to settings
    model_to_use = model or default_model

    # Validate required parameters
    if not model_to_use:
        raise ValueError("Model must be provided either as parameter or via LITELLM_MODEL environment variable")

    if not user_prompt and not images:
        raise ValueError("Either user_prompt or images must be provided")

    # Build messages array
    messages = []

    # Add system prompt if provided
    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    # Add history if provided
    if history:
        messages.extend(history)

    # Build user message content
    if images:
        # Multimodal message with images
        # Normalize images to a list
        image_list = [images] if isinstance(images, str) else images

        # Build content array with text and images
        content = []

        # Add text content if provided
        if user_prompt:
            content.append({
                "type": "text",
                "text": user_prompt
            })

        # Add image content
        for image in image_list:
            image_url = _prepare_image_url(image)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            })

        messages.append({
            "role": "user",
            "content": content
        })
    else:
        # Text-only message
        messages.append({
            "role": "user",
            "content": user_prompt
        })

    # Get cached OpenAI client pointing to LiteLLM proxy
    client = _get_client(api_base, api_key)

    # Prepare completion parameters
    completion_params = {
        "model": model_to_use,
        "messages": messages,
        "temperature": temperature,
    }

    # Add optional parameters
    if max_tokens:
        completion_params["max_tokens"] = max_tokens

    # Add any additional kwargs
    completion_params.update(kwargs)

    try:
        from .metrics import LLM_CALLS_TOTAL, LLM_LATENCY
        import time as _time
        _t0 = _time.monotonic()
    except Exception:
        _t0 = None

    try:
        # Make the API call using OpenAI client
        response = client.chat.completions.create(**completion_params)

        if _t0 is not None:
            LLM_LATENCY.labels(stage="chat").observe(_time.monotonic() - _t0)
            LLM_CALLS_TOTAL.labels(stage="chat", success="true").inc()

        # Extract and return the response text
        return response.choices[0].message.content

    except Exception as e:
        if _t0 is not None:
            LLM_CALLS_TOTAL.labels(stage="chat", success="false").inc()
        raise Exception(f"LLM API call failed: {str(e)}") from e


def chat_completion_stream(
    model: Optional[str] = None,
    user_prompt: str = "",
    system_prompt: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    **kwargs: Any,
) -> Generator[str, None, None]:
    """Stream a chat completion, yielding text chunks as they arrive.

    Same parameters as chat_completion() (minus images support).
    Yields str chunks that can be concatenated into the full response.
    """
    from .settings import get_settings
    s = get_settings()
    api_base = s.litellm_url
    api_key = s.litellm_api_key
    model_to_use = model or s.litellm_model

    if not model_to_use:
        raise ValueError("Model must be provided or set via LITELLM_MODEL")
    if not user_prompt:
        raise ValueError("user_prompt must be provided")

    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    client = _get_client(api_base, api_key)
    completion_params: Dict[str, Any] = {
        "model": model_to_use,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if max_tokens:
        completion_params["max_tokens"] = max_tokens
    completion_params.update(kwargs)

    try:
        from .metrics import LLM_CALLS_TOTAL, LLM_LATENCY
        import time as _time
        _t0 = _time.monotonic()
    except Exception:
        _t0 = None

    try:
        response = client.chat.completions.create(**completion_params)
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

        if _t0 is not None:
            LLM_LATENCY.labels(stage="chat_stream").observe(
                _time.monotonic() - _t0
            )
            LLM_CALLS_TOTAL.labels(stage="chat_stream", success="true").inc()

    except Exception as e:
        if _t0 is not None:
            LLM_CALLS_TOTAL.labels(stage="chat_stream", success="false").inc()
        raise Exception(f"LLM streaming API call failed: {str(e)}") from e


def chat_completion_with_usage(
    model: Optional[str] = None,
    user_prompt: str = "",
    system_prompt: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    images: Optional[Union[str, List[str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    **kwargs: Any
) -> LLMResult:
    """Same as chat_completion but returns an LLMResult with token usage.

    See chat_completion() for full parameter docs.
    """
    from .settings import get_settings
    s = get_settings()
    api_base = s.litellm_url
    api_key = s.litellm_api_key
    default_model = s.litellm_model

    model_to_use = model or default_model
    if not model_to_use:
        raise ValueError("Model must be provided either as parameter or via LITELLM_MODEL environment variable")
    if not user_prompt and not images:
        raise ValueError("Either user_prompt or images must be provided")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        messages.extend(history)

    if images:
        image_list = [images] if isinstance(images, str) else images
        content = []
        if user_prompt:
            content.append({"type": "text", "text": user_prompt})
        for image in image_list:
            image_url = _prepare_image_url(image)
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": user_prompt})

    client = _get_client(api_base, api_key)
    completion_params = {"model": model_to_use, "messages": messages, "temperature": temperature}
    if max_tokens:
        completion_params["max_tokens"] = max_tokens
    completion_params.update(kwargs)

    try:
        from .metrics import LLM_CALLS_TOTAL, LLM_LATENCY
        import time as _time
        _t0 = _time.monotonic()
    except Exception:
        _t0 = None

    try:
        response = client.chat.completions.create(**completion_params)
        usage = response.usage

        if _t0 is not None:
            LLM_LATENCY.labels(stage="chat").observe(_time.monotonic() - _t0)
            LLM_CALLS_TOTAL.labels(stage="chat", success="true").inc()

        return LLMResult(
            content=response.choices[0].message.content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )
    except Exception as e:
        if _t0 is not None:
            LLM_CALLS_TOTAL.labels(stage="chat", success="false").inc()
        raise Exception(f"LLM API call failed: {str(e)}") from e


def get_embeddings_batch(
    texts: List[str],
    model: Optional[str] = None,
    dimensions: Optional[int] = None,
    batch_size: Optional[int] = None,
    **kwargs: Any,
) -> List[List[float]]:
    """Get embeddings for multiple texts in batched API calls.

    Sends texts in batches to the embedding API, which is significantly
    faster than calling get_embedding() in a loop.

    Args:
        texts: List of texts to embed.
        model: Embedding model name. Falls back to settings.
        dimensions: Vector dimensions. Falls back to settings.
        batch_size: Max texts per API call. Falls back to
            settings.embedding_batch_size (default 50).
        **kwargs: Additional params forwarded to embeddings API.

    Returns:
        List of embedding vectors, one per input text, in the same order.
    """
    from .settings import get_settings
    s = get_settings()
    api_base = s.litellm_url
    api_key = s.litellm_api_key
    model_to_use = model or s.litellm_embedding_model
    dimensions_to_use = dimensions if dimensions is not None else s.litellm_embedding_model_dimensions
    effective_batch_size = batch_size or s.embedding_batch_size

    if not model_to_use:
        raise ValueError("Model must be provided or set via LITELLM_EMBEDDING_MODEL")
    if not texts:
        raise ValueError("texts list cannot be empty")

    client = _get_client(api_base, api_key)
    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), effective_batch_size):
        batch = texts[i : i + effective_batch_size]

        embedding_params: Dict[str, Any] = {
            "model": model_to_use,
            "input": batch,
        }
        if dimensions_to_use is not None:
            embedding_params["dimensions"] = dimensions_to_use
        embedding_params.update(kwargs)

        try:
            from .metrics import EMBEDDING_CALLS_TOTAL, EMBEDDING_LATENCY
            import time as _time
            _t0 = _time.monotonic()
        except Exception:
            _t0 = None

        try:
            response = client.embeddings.create(**embedding_params)
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([item.embedding for item in sorted_data])
            if _t0 is not None:
                EMBEDDING_LATENCY.observe(_time.monotonic() - _t0)
                EMBEDDING_CALLS_TOTAL.inc()
        except Exception as e:
            raise Exception(
                f"Batch embedding API call failed (batch starting at index {i}): {e}"
            ) from e

    return all_embeddings


def get_embedding(
    text: str,
    model: Optional[str] = None,
    dimensions: Optional[int] = None,
    **kwargs: Any
) -> List[float]:
    """
    Get text embedding from LiteLLM Proxy (OpenAI-compatible interface).

    Args:
        text: The text to get embedding for.
        model: Embedding model name to use. If None, uses LITELLM_EMBEDDING_MODEL from environment.
        dimensions: The number of dimensions for the embedding. If None, uses LITELLM_EMBEDDING_MODEL_DIMENSIONS from environment.
                   Note: Not all models support custom dimensions.
        **kwargs: Additional parameters to pass to OpenAI embeddings API.

    Returns:
        List[float]: The embedding vector as a list of floats.

    Raises:
        ValueError: If required environment variables are not set.
        Exception: If the API call fails.

    Example:
        >>> embedding = get_embedding(
        ...     text="Hello, world!",
        ...     model="text-embedding-ada-002"
        ... )
        >>> print(f"Embedding dimensions: {len(embedding)}")
        >>> print(f"First few values: {embedding[:5]}")
    """
    # Get configuration from settings
    from .settings import get_settings
    s = get_settings()
    api_base = s.litellm_url
    api_key = s.litellm_api_key
    default_model = s.litellm_embedding_model

    # Use provided model or fall back to settings
    model_to_use = model or default_model

    # Use provided dimensions or fall back to settings
    dimensions_to_use = dimensions
    if dimensions_to_use is None:
        dimensions_to_use = s.litellm_embedding_model_dimensions

    # Validate required parameters
    if not model_to_use:
        raise ValueError("Model must be provided either as parameter or via LITELLM_EMBEDDING_MODEL environment variable")

    if not text:
        raise ValueError("text cannot be empty")

    # Get cached OpenAI client pointing to LiteLLM proxy
    client = _get_client(api_base, api_key)

    # Prepare embedding parameters
    embedding_params = {
        "model": model_to_use,
        "input": text,
    }

    # Add dimensions if specified
    if dimensions_to_use is not None:
        embedding_params["dimensions"] = dimensions_to_use

    # Add any additional kwargs
    embedding_params.update(kwargs)

    try:
        from .metrics import EMBEDDING_CALLS_TOTAL, EMBEDDING_LATENCY
        import time as _time
        _t0 = _time.monotonic()
    except Exception:
        _t0 = None

    try:
        # Make the API call using OpenAI client
        response = client.embeddings.create(**embedding_params)

        if _t0 is not None:
            EMBEDDING_LATENCY.observe(_time.monotonic() - _t0)
            EMBEDDING_CALLS_TOTAL.inc()

        # Extract and return the embedding vector
        return response.data[0].embedding

    except Exception as e:
        raise Exception(f"Embedding API call failed: {str(e)}") from e
