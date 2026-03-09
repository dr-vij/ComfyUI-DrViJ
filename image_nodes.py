import torch

from .mask_utils import _resize_mask, _to_batch_mask


class DrViJImageMaskColorLerp:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "red": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
                "green": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
                "blue": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "DrViJ/image"
    DESCRIPTION = "Lerps between source image and a solid RGB color using the mask."

    def apply(self, image, mask, red, green, blue):
        image = image.float()
        mask = _to_batch_mask(mask.float())

        img_b, img_h, img_w, _ = image.shape
        mask = _resize_mask(mask, img_h, img_w)

        if mask.shape[0] < img_b:
            repeat_count = img_b - mask.shape[0]
            mask = torch.cat((mask, mask[-1:].repeat(repeat_count, 1, 1)), dim=0)
        elif mask.shape[0] > img_b:
            mask = mask[:img_b]

        mask = torch.clamp(mask, 0.0, 1.0).unsqueeze(-1)
        color = torch.tensor(
            [red, green, blue], dtype=image.dtype, device=image.device
        ).view(1, 1, 1, 3) / 255.0

        result = image * (1.0 - mask) + color * mask
        return (torch.clamp(result, 0.0, 1.0),)
