import base64
import importlib.util
import mimetypes
import os

try:
    from PIL import Image
except Exception:  # noqa: BLE001
    Image = None

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

try:
    from google import genai
    from google.genai import types
except Exception:  # noqa: BLE001
    genai = None
    types = None

try:
    from openai import OpenAI
except Exception:  # noqa: BLE001
    OpenAI = None

try:
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Gemma3ForConditionalGeneration,
        Qwen3_5ForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
    )
except Exception:  # noqa: BLE001
    AutoModelForImageTextToText = None
    AutoProcessor = None
    Gemma3ForConditionalGeneration = None
    Qwen3_5ForConditionalGeneration = None
    Qwen3VLForConditionalGeneration = None


class OnlineModel:
    def __init__(self, model_name, api_key=None, base_url=None, max_tokens=12800):
        if not model_name:
            raise ValueError("model_name must not be empty.")

        self.model_name = model_name
        self.api_key = api_key if api_key is not None else os.getenv("DMXAPI_API_KEY")
        self.base_url = base_url if base_url is not None else os.getenv("DMXAPI_BASE_URL")
        self.max_tokens = max_tokens
        self._openai_client = None

        model_name_lower = self.model_name.lower()
        if "gpt" in model_name_lower:
            self.generate = self._gpt_generate
        elif "gemini" in model_name_lower:
            self.generate = self._gemini_generate
        else:
            self.generate = self._openai_generate

    def _get_openai_client(self):
        if OpenAI is None:
            raise ImportError(
                "openai is not installed. Please install it to use OpenAI-compatible online models."
            )

        if not self.api_key:
            raise ValueError("Missing api_key. Please pass api_key or set DMXAPI_API_KEY.")

        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._openai_client

    def _get_gemini_base_url(self):
        gemini_base_url = (self.base_url or "https://www.dmxapi.cn").rstrip("/")

        lower_url = gemini_base_url.lower()
        if lower_url.endswith("/v1beta"):
            gemini_base_url = gemini_base_url[:-7]
        elif lower_url.endswith("/v1"):
            gemini_base_url = gemini_base_url[:-3]

        return gemini_base_url

    def _load_image_as_base64(self, image):
        if isinstance(image, str) and os.path.exists(image):
            mime_type, _ = mimetypes.guess_type(image)
            if mime_type is None:
                mime_type = "application/octet-stream"
            with open(image, "rb") as f:
                base64_image = base64.b64encode(f.read()).decode("utf-8")
            image_url = f"data:{mime_type};base64,{base64_image}"
        else:
            image_url = image
        return image_url

    def _openai_generate(self, prompt, system_prompt=None, image=None):
        client = self._get_openai_client()
        messages = []
        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                }
            )

        content = []
        if image is not None:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._load_image_as_base64(image)},
                }
            )

        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})

        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )

        content_text = response.choices[0].message.content
        if isinstance(content_text, str):
            return content_text

        if isinstance(content_text, list):
            text_chunks = []
            for item in content_text:
                if isinstance(item, dict):
                    text = item.get("text")
                else:
                    text = getattr(item, "text", None)
                if text:
                    text_chunks.append(text)
            return "".join(text_chunks)

        return ""

    def _gemini_generate(self, prompt, system_prompt=None, image=None):
        if genai is None or types is None:
            raise ImportError(
                "google-genai is not installed. Please install it to use Gemini models."
            )

        if not self.api_key:
            raise ValueError("Missing api_key. Please pass api_key or set DMXAPI_API_KEY.")

        gemini_base_url = self._get_gemini_base_url()
        client = genai.Client(api_key=self.api_key, http_options={"base_url": gemini_base_url})
        parts = []

        if image is not None:
            if not isinstance(image, str) or not os.path.exists(image):
                raise FileNotFoundError(
                    "Gemini currently expects a local image path string. "
                    f"Got: {type(image).__name__}"
                )

            mime_type, _ = mimetypes.guess_type(image)
            if mime_type is None:
                mime_type = "application/octet-stream"

            with open(image, "rb") as f:
                image_data = f.read()

            parts.append(
                types.Part(
                    inline_data=types.Blob(
                        mime_type=mime_type,
                        data=image_data,
                    ),
                    media_resolution={"level": "media_resolution_high"},
                )
            )

        parts.append(types.Part(text=prompt))
        thinking_level = "minimal" if "flash" in self.model_name.lower() else "low"

        config_kwargs = {
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
            "max_output_tokens": self.max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        config = types.GenerateContentConfig(**config_kwargs)
        contents = types.Content(role="user", parts=parts)
        response = client.models.generate_content(
            model=self.model_name,
            contents=[contents],
            config=config,
        )
        return response.text or ""

    def _gpt_generate(self, prompt, system_prompt=None, image=None):
        client = self._get_openai_client()
        messages = []
        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                }
            )
        content = []
        if image is not None:
            content.append(
                {
                    "type": "input_image",
                    "image_url": self._load_image_as_base64(image),
                }
            )

        content.append({"type": "input_text", "text": prompt})
        messages.append({"role": "user", "content": content})

        kwargs = {
            "model": self.model_name,
            "input": messages,
            "max_output_tokens": self.max_tokens,
            "reasoning": {"effort": "none"},
        }

        response = client.responses.create(**kwargs)

        output_text = getattr(response, "output_text", None)
        if output_text:
            return output_text

        text_chunks = []
        for output_item in getattr(response, "output", []):
            for content_item in getattr(output_item, "content", []):
                text = getattr(content_item, "text", None)
                if text:
                    text_chunks.append(text)

        return "".join(text_chunks)


class LocalModel:
    MAX_IMAGE_EDGE = 336

    def __init__(self, model_path, max_tokens=1000, device="cuda"):
        if torch is None or AutoProcessor is None:
            raise ImportError(
                "LocalModel requires torch and transformers. Please install them first."
            )

        self.model_path = self._resolve_model_path(model_path)
        self.device = self._normalize_device(device)
        self.max_tokens = max_tokens
        self.model = None
        self.processor = None
        self.input_device = self.device
        self._load_model()

    def _normalize_device(self, device):
        if torch is None:
            if device == "auto":
                return "cpu"
            if isinstance(device, str) and device.startswith("cuda"):
                print("PyTorch is not available, falling back to CPU.")
                return "cpu"
            return device

        if device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"

        if device == "cuda":
            if torch.cuda.is_available():
                return "cuda:0"
            print("CUDA is not available, falling back to CPU.")
            return "cpu"

        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            print("CUDA is not available, falling back to CPU.")
            return "cpu"
        return device

    def _resolve_model_path(self, model_path):
        if os.path.exists(model_path):
            return model_path

        path = os.path.join("models", model_path)
        if os.path.exists(path):
            print(f"Found model at: {path}")
            return path

        return model_path

    def _load_model(self):
        if torch is None or AutoProcessor is None:
            raise ImportError(
                "LocalModel requires torch and transformers. Please install them first."
            )

        print(f"Loading model from {self.model_path} on {self.device}...", flush=True)

        model_path_lower = self.model_path.lower()
        use_cuda = isinstance(self.device, str) and self.device.startswith("cuda")
        default_attn = self._select_attention_backend(use_cuda)

        common_kwargs = {
            "torch_dtype": torch.bfloat16 if use_cuda else torch.float32,
        }
        if use_cuda:
            common_kwargs["device_map"] = {"": self.device}

        if "qwen3.5" in model_path_lower or "qwen3_5" in model_path_lower:
            if Qwen3_5ForConditionalGeneration is None:
                raise ImportError(
                    "Qwen3.5 requires a recent transformers build with "
                    "Qwen3_5ForConditionalGeneration."
                )
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation=default_attn,
                **common_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path)
        elif "qwen3" in model_path_lower:
            if Qwen3VLForConditionalGeneration is None:
                raise ImportError(
                    "Qwen3-VL requires a transformers build with "
                    "Qwen3VLForConditionalGeneration."
                )
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation=default_attn,
                **common_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path)
        elif "internvl" in model_path_lower:
            internvl_kwargs = dict(common_kwargs)
            if "internvl3.5" in model_path_lower or "internvl3_5" in model_path_lower:
                internvl_kwargs["trust_remote_code"] = True
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                attn_implementation=default_attn,
                **internvl_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=internvl_kwargs.get("trust_remote_code", False),
            )
        elif "gemma-3" in model_path_lower:
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation=default_attn,
                **common_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path)
        elif "mistral-small-3.1" in model_path_lower:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                attn_implementation="sdpa",
                **common_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path, fix_mistral_regex=True)
        else:
            raise ValueError(f"Unsupported model type: {self.model_path}")

        if not use_cuda:
            self.model = self.model.to(self.device)
        self._configure_padding_side()
        self.model.eval()
        print(f"Model loaded: path={self.model_path}, device={self.device}", flush=True)

    def _select_attention_backend(self, use_cuda):
        if not use_cuda:
            return "sdpa"
        if importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
        print("flash-attn is not installed, falling back to SDPA.")
        return "sdpa"

    def _configure_padding_side(self):
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            return

        model_path_lower = str(self.model_path).lower()
        if any(
            model_name in model_path_lower
            for model_name in (
                "qwen2.5-vl",
                "qwen2_5_vl",
                "qwen3.5",
                "qwen3_5",
                "qwen3",
                "internvl",
                "gemma-3",
                "mistral-small-3.1",
            )
        ):
            tokenizer.padding_side = "left"

    def _move_inputs_to_model_device(self, inputs):
        inputs = inputs.to(self.input_device)
        model_dtype = getattr(self.model, "dtype", None)

        if model_dtype is None:
            return inputs

        for key, value in inputs.items():
            if torch.is_tensor(value) and torch.is_floating_point(value):
                inputs[key] = value.to(dtype=model_dtype)

        return inputs

    def _build_messages(self, prompt, system_prompt=None, image=None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})

        content = []
        if image:
            if isinstance(image, str) and not os.path.exists(image):
                raise FileNotFoundError(f"Image file not found: {image}")

            content.append(
                {
                    "type": "image",
                    "image": self._normalize_image_for_processor(image),
                }
            )

        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return messages

    def _chat_template_kwargs(self):
        model_path_lower = str(self.model_path).lower()
        if "qwen3.5" in model_path_lower or "qwen3_5" in model_path_lower:
            return {"enable_thinking": False}
        return {}

    def _is_qwen35(self):
        model_path_lower = str(self.model_path).lower()
        return "qwen3.5" in model_path_lower or "qwen3_5" in model_path_lower

    def _batched_conversations(self, messages):
        if messages and isinstance(messages[0], list):
            return list(messages), True
        return [messages], False

    def _normalize_image_for_processor(self, image):
        if Image is None or image is None:
            return image
        if isinstance(image, str):
            if not os.path.exists(image):
                return image
            loaded_image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            loaded_image = image.convert("RGB")
        else:
            return image

        width, height = loaded_image.size
        longest_edge = max(width, height)
        if longest_edge <= self.MAX_IMAGE_EDGE:
            return loaded_image

        scale = self.MAX_IMAGE_EDGE / float(longest_edge)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        return loaded_image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)

    def _batch_images_from_messages(self, messages):
        conversations, _ = self._batched_conversations(messages)
        batch_images = []
        for conversation in conversations:
            images = []
            for message in conversation:
                for content in message.get("content", []):
                    if content.get("type") == "image":
                        for key in ("image", "url", "path", "base64"):
                            if key in content:
                                images.append(self._normalize_image_for_processor(content[key]))
                                break
            batch_images.append(images)
        return batch_images

    def _apply_chat_template(self, messages, **kwargs):
        template_kwargs = dict(kwargs)
        if self._is_qwen35() and not template_kwargs.get("tokenize", False):
            for key, value in self._chat_template_kwargs().items():
                template_kwargs.setdefault(key, value)
            return self.processor.tokenizer.apply_chat_template(messages, **template_kwargs)
        return self.processor.apply_chat_template(messages, **template_kwargs)

    def _prepare_generation_inputs(self, messages, *, padding: bool):
        prompt = self._apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        batch_images = self._batch_images_from_messages(messages)
        images_exist = any(image is not None for image_list in batch_images for image in image_list)
        processor_kwargs = {
            "text": prompt,
            "return_tensors": "pt",
            "padding": padding,
        }
        if images_exist:
            processor_kwargs["images"] = batch_images
        tokenizer = getattr(self.processor, "tokenizer", None)
        bos_token = getattr(tokenizer, "bos_token", None)
        single_prompt = prompt[0] if isinstance(prompt, list) else prompt
        if bos_token is not None and isinstance(single_prompt, str) and single_prompt.startswith(bos_token):
            processor_kwargs["add_special_tokens"] = False
        return self.processor(**processor_kwargs)

    def _decode_generated_ids(self, inputs, generated_ids):
        input_ids = getattr(inputs, "input_ids", None)
        if input_ids is not None:
            input_lengths = [input_ids.shape[1]] * input_ids.shape[0]
        else:
            attention_mask = getattr(inputs, "attention_mask", None)
            if attention_mask is not None:
                input_lengths = attention_mask.sum(dim=1).tolist()
            else:
                input_lengths = [len(output_ids) for output_ids in generated_ids]

        generated_ids_trimmed = [
            output_ids[input_length:]
            for input_length, output_ids in zip(input_lengths, generated_ids)
        ]

        return self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def _generation_kwargs(self):
        tokenizer = getattr(self.processor, "tokenizer", None)
        generation_config = getattr(self.model, "generation_config", None)
        pad_token_id = getattr(generation_config, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "pad_token_id", None)

        eos_token_id = getattr(generation_config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
        elif isinstance(eos_token_id, tuple):
            eos_token_id = list(eos_token_id)

        if pad_token_id is None:
            if isinstance(eos_token_id, list):
                pad_token_id = eos_token_id[0] if eos_token_id else None
            else:
                pad_token_id = eos_token_id
        generation_kwargs = {
            "max_new_tokens": self.max_tokens,
            "do_sample": False,
        }
        if pad_token_id is not None:
            generation_kwargs["pad_token_id"] = pad_token_id
        if eos_token_id is not None:
            generation_kwargs["eos_token_id"] = eos_token_id
        return generation_kwargs

    def generate(self, prompt, system_prompt=None, image=None):
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not initialized.")

        messages = self._build_messages(prompt, system_prompt=system_prompt, image=image)
        inputs = self._prepare_generation_inputs(messages, padding=False)
        inputs = self._move_inputs_to_model_device(inputs)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **self._generation_kwargs(),
            )

        output_text = self._decode_generated_ids(inputs, generated_ids)
        return output_text[0] if output_text else ""

    def generate_batch(self, prompts, system_prompts=None, images=None):
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not initialized.")

        if not prompts:
            return []

        if system_prompts is None:
            system_prompts = [None] * len(prompts)
        if images is None:
            images = [None] * len(prompts)

        if len(system_prompts) != len(prompts):
            raise ValueError("system_prompts must have the same length as prompts.")
        if len(images) != len(prompts):
            raise ValueError("images must have the same length as prompts.")

        batched_messages = [
            self._build_messages(prompt, system_prompt=system_prompt, image=image)
            for prompt, system_prompt, image in zip(prompts, system_prompts, images)
        ]

        inputs = self._prepare_generation_inputs(batched_messages, padding=True)
        inputs = self._move_inputs_to_model_device(inputs)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **self._generation_kwargs(),
            )

        return self._decode_generated_ids(inputs, generated_ids)
