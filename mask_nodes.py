import torch

from .mask_utils import _resize_mask, _to_batch_mask


class DrViJMaskOr:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK",)}}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "mask_or"
    CATEGORY = "DrViJ/mask"
    DESCRIPTION = "Combines one mask, a mask batch, or a list of masks using logical OR."
    INPUT_IS_LIST = True

    def mask_or(self, mask):
        masks = list(mask) if isinstance(mask, (list, tuple)) else [mask]
        if len(masks) == 0:
            return (torch.zeros((1, 64, 64), dtype=torch.float32),)

        prepared = [_to_batch_mask(m.float()) for m in masks]
        target_h, target_w = prepared[0].shape[1], prepared[0].shape[2]

        combined = None
        for m in prepared:
            m = _resize_mask(m, target_h, target_w)
            mask_union = torch.any(m > 0.0, dim=0)
            combined = mask_union if combined is None else (combined | mask_union)

        return (combined.to(dtype=torch.float32).unsqueeze(0),)
