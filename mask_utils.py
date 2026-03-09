import comfy.utils
import torch


def _to_batch_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        return mask.unsqueeze(0)
    if mask.ndim == 3:
        return mask
    if mask.ndim == 4 and mask.shape[1] == 1:
        return mask[:, 0, :, :]
    if mask.ndim == 4 and mask.shape[-1] == 1:
        return mask[:, :, :, 0]
    raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")


def _resize_mask(mask: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    if mask.shape[1:] == (target_h, target_w):
        return mask

    mask_rgb = mask.unsqueeze(1).expand(-1, 3, -1, -1)
    resized = comfy.utils.common_upscale(
        mask_rgb,
        target_w,
        target_h,
        upscale_method="bicubic",
        crop="center",
    )
    return resized[:, 0, :, :]
