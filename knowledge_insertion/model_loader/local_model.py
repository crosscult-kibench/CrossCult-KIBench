import importlib.util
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
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Gemma3ForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3_5ForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
    )
except Exception:  # noqa: BLE001
    AutoModelForImageTextToText = None
    AutoProcessor = None
    Gemma3ForConditionalGeneration = None
    Qwen2_5_VLForConditionalGeneration = None
    Qwen3_5ForConditionalGeneration = None
    Qwen3VLForConditionalGeneration = None


class LocalModel:
    MAX_IMAGE_EDGE = 336

    def __init__(self, model_path, max_tokens=100, device="cuda"):
        if torch is None or AutoProcessor is None:
            raise ImportError(
                "LocalModel requires torch and transformers. Please install them first."
            )

        self.model_path = self._resolve_model_path(model_path)
        self.device = self._normalize_device(device)
        self.max_tokens = max_tokens
        self.model = None
        self.processor = None
        self._normalized_image_cache = {}
        self._load_model()

    def _normalize_device(self, device):
        if torch is None:
            if device == "auto":
                return "cpu"
            if isinstance(device, str) and device.startswith("cuda"):
                raise RuntimeError("PyTorch is not available, but a CUDA device was explicitly requested.")
            return device

        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"

        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested, but torch.cuda.is_available() is False.")
        return device

    def _resolve_model_path(self, model_path):
        if os.path.exists(model_path):
            return model_path

        return model_path

    def _load_model(self):
        if torch is None or AutoProcessor is None:
            raise ImportError(
                "LocalModel requires torch and transformers. Please install them first."
            )

        print(f"Loading model from {self.model_path}...")

        model_path_lower = self.model_path.lower()
        use_cuda = isinstance(self.device, str) and self.device.startswith("cuda")
        default_attn = self._select_attention_backend(use_cuda)

        common_kwargs = {
            "torch_dtype": torch.bfloat16 if use_cuda else torch.float32,
        }
        if use_cuda:
            common_kwargs["device_map"] = "auto"

        if "qwen2.5-vl" in model_path_lower or "qwen2_5_vl" in model_path_lower:
            if Qwen2_5_VLForConditionalGeneration is None:
                raise ImportError(
                    "Qwen2.5-VL requires a transformers build with "
                    "Qwen2_5_VLForConditionalGeneration."
                )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation=default_attn,
                **common_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path)
        elif "qwen3.5" in model_path_lower or "qwen3_5" in model_path_lower:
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
        inputs = inputs.to(self.model.device)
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
            cached_image = self._normalized_image_cache.get(image)
            if cached_image is not None:
                return cached_image
            loaded_image = Image.open(image)
        elif isinstance(image, Image.Image):
            loaded_image = image
        else:
            return image

        if loaded_image.mode != "RGB":
            loaded_image = loaded_image.convert("RGB")

        width, height = loaded_image.size
        longest_edge = max(width, height)
        if longest_edge <= self.MAX_IMAGE_EDGE:
            if isinstance(image, str):
                self._normalized_image_cache[image] = loaded_image
            return loaded_image

        scale = self.MAX_IMAGE_EDGE / float(longest_edge)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized_image = loaded_image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        if isinstance(image, str):
            self._normalized_image_cache[image] = resized_image
        return resized_image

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
                                if key == "image":
                                    images.append(content[key])
                                else:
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
            "images": batch_images if images_exist else None,
            "return_tensors": "pt",
            "padding": padding,
        }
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
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if pad_token_id is None:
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
