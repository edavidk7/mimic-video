import torch


def default_inference_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_inference_dtype(device: str | torch.device) -> torch.dtype:
    device_type = torch.device(device).type
    if device_type == "cuda":
        return torch.bfloat16
    if device_type == "mps":
        return torch.float16
    return torch.float32


def default_video_inference_dtype(device: str | torch.device) -> torch.dtype:
    return default_inference_dtype(device)


def default_action_inference_dtype(device: str | torch.device) -> torch.dtype:
    device_type = torch.device(device).type
    if device_type == "mps":
        return torch.float32
    return default_inference_dtype(device)


def empty_cache(device: str | torch.device) -> None:
    device_type = torch.device(device).type
    if device_type == "cuda":
        torch.cuda.empty_cache()
    elif device_type == "mps":
        torch.mps.empty_cache()


def cuda_graphs_available(device: str | torch.device) -> bool:
    return torch.device(device).type == "cuda"
