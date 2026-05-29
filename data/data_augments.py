import torch
import random
import numpy as np
import torch.nn.functional as F
""" 
Functions for Video Data augmentation. 
Transforms are applied to the tensor frames of shape (frames_per_slide, height, width).
"""
class TensorRandomFlip:
    """Randomly flips the tensor horizontally or vertically."""
    def __init__(self, horizontal=True, vertical=False, p=0.5):
        self.horizontal = horizontal
        self.vertical = vertical
        self.p = p

    def __call__(self, frames):
        # Get 2 random numbers for horizontal and vertical flips
        rands = np.random.rand(2)
        if rands[0] < self.p and self.horizontal:
            frames = torch.flip(frames, dims=[2])
        if rands[1] < self.p and self.vertical:
            frames = torch.flip(frames, dims=[1])
        return frames
        

class TensorNormalize01:
    """Normalizes the tensor into 0 and 1"""
    def __init__(self):
        pass

    def __call__(self, frames):
        return frames / 255.0
    

class TensorNormalize:
    """Normalizes the tensor with the given mean and std.
        Mean and std not calculated yet.
    """
    def __init__(self, mean=0.5, std=0.5):
        self.mean = mean
        self.std = std

    def __call__(self, frames):
        # return (frames/255.0 - self.mean) / self.std        
        for i in range(len(frames.shape) - 1):
            m = torch.tensor(self.mean, dtype=torch.float32).unsqueeze(0)
            s = torch.tensor(self.std, dtype=torch.float32).unsqueeze(0)

        return (frames - m) / s

class TensorRandomScaling:
    """Randomly scales the tensor (image) within a specified range."""
    def __init__(self, scale_range=(0.8, 1.2)):
        """
        Args:
            scale_range (tuple): A tuple (min_scale, max_scale) specifying the range for scaling.
        """
        assert len(scale_range) == 2, "scale_range must be a tuple with (min_scale, max_scale)."
        assert scale_range[0] > 0 and scale_range[1] > 0, "Scaling factors must be positive."
        self.scale_range = scale_range

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (batch_size, height, width).
        
        Returns:
            torch.Tensor: Scaled tensor of the same shape.
        """
        frames_per_slide, height, width = frames.shape
        
        # Randomly choose a scaling factor
        scale = random.uniform(*self.scale_range)

        # New height and width after scaling
        new_height = int(height * scale)
        new_width = int(width * scale)

        # Add channel dimension
        frames = frames.unsqueeze(1).float()

        # Resize the tensor
        resized_frames = F.interpolate(
            frames,  # Add channel dimension: (frames_per_slide, 1, height, width)
            size=(new_height, new_width),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # Remove channel dimension: (frames_per_slide, new_height, new_width)

        # Center-crop or pad to return to original size
        if scale > 1.0:  # Scale up: Center crop
            start_y = (new_height - height) // 2
            start_x = (new_width - width) // 2
            scaled_frames = resized_frames[:, start_y:start_y + height, start_x:start_x + width]
        else:  # Scale down: Pad
            pad_y = (height - new_height) // 2
            pad_x = (width - new_width) // 2
            padding = (pad_x, width - new_width - pad_x, pad_y, height - new_height - pad_y)
            scaled_frames = F.pad(resized_frames, padding, mode='constant', value=0)

        return scaled_frames.squeeze(1).type_as(frames)


class TensorCenterCrop:
    """Center crop the tensor (image) within a specified range."""
    def __init__(self, crop_size=(112,112)):
        """
        Args:
            crop_size (tuple): A tuple (height, width) specifying image size after crop.
        """
        assert len(crop_size) == 2, "Target size must be a tuple with (height, width)."        
        self.crop_size = crop_size

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (batch_size, height, width).
        
        Returns:
            torch.Tensor: Scaled tensor of the same shape.
        """
        frames_per_slide, height, width = frames.shape
        
        crop_height = self.crop_size[0]
        crop_width = self.crop_size[1]
        # Randomly choose a scaling factor        
        start_y = (height - crop_height) // 2
        start_x = (width - crop_width) // 2
        cropped_frames = frames[:, start_y:start_y + crop_height, start_x:start_x + crop_width]
    

        return cropped_frames.type_as(frames)

class TensorRandomCrop:
    """Center crop the tensor (image) within a specified range."""
    def __init__(self, crop_size=(112,112)):
        """
        Args:
            crop_size (tuple): A tuple (height, width) specifying image size after crop.
        """
        assert len(crop_size) == 2, "Target size must be a tuple with (height, width)."        
        self.crop_size = crop_size

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (batch_size, height, width).
        
        Returns:
            torch.Tensor: Scaled tensor of the same shape.
        """
        frames_per_slide, height, width = frames.shape
        
        crop_height = self.crop_size[0]
        crop_width = self.crop_size[1]


        start_y = random.randint(0, height - crop_height)
        start_x = random.randint(0, width - crop_width)

        cropped_frames = frames[:, start_y:start_y + crop_height, start_x:start_x + crop_width]
    

        return cropped_frames.type_as(frames)


class TensorResize:
    """Resizes the tensor (image)"""
    def __init__(self, target_size=(112,112)):
        """
        Args:
            target_size (tuple): A tuple (height, width) specifying image size after resize.
        """
        assert len(target_size) == 2, "scale_range must be a tuple with (min_scale, max_scale)."        
        self.target_size = target_size

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (batch_size, height, width).
        
        Returns:
            torch.Tensor: Resized tensor of the same shape.
        """
        frames_per_slide, height, width = frames.shape
        

        # New height and width after scaling
        new_height = self.target_size[0]
        new_width = self.target_size[1]

        # Add channel dimension
        frames = frames.unsqueeze(1).float()        

        # Resize the tensor
        resized_frames = F.interpolate(
            frames,  # Add channel dimension: (frames_per_slide, 1, height, width)
            size=(new_height, new_width),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # Remove channel dimension: (frames_per_slide, new_height, new_width)

        return resized_frames.squeeze(1).type_as(frames)

    

# TransformRotation
# [N, H, W] shape의 video tensor를 입력으로 받아서, angle 을 범위 내에서 랜덤하게 선택하고, angle로 모든 frame을 회전시킨다.
# torchvision.transforms.RandomRotation을 활용하면 될 것 같다.
import torchvision.transforms.functional as TF

class TensorRandomRotation:
    """Randomly rotates the tensor (image) within a specified angle range."""
    def __init__(self, degrees):
        """
        Args:
            degrees (sequence or float or int): Range of degrees to select from. If degrees is a number instead of sequence like (min, max), the range of degrees will be (-degrees, +degrees).
        """
        if isinstance(degrees, (int, float)):
            if degrees < 0:
                raise ValueError("If degrees is a single number, it must be positive.")
            self.degrees = (-degrees, degrees)
        else:
            self.degrees = degrees

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (frames_per_slide, height, width).
        
        Returns:
            torch.Tensor: Rotated tensor of the same shape.
        """
        # Randomly choose an angle
        angle = random.uniform(self.degrees[0], self.degrees[1])
        
        # Add channel dimension for each frame
        frames = frames.unsqueeze(1)  # Shape becomes [N, 1, H, W]
        
        # Rotate all frames at once
        rotated_frames = TF.rotate(frames, angle)
        
        # Remove channel dimension
        return rotated_frames.squeeze(1)

class TensorRandomRotation90:
    """Randomly rotates the tensor (image) within a specified angle range."""
    def __init__(self):
        pass

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (frames_per_slide, height, width).
        
        Returns:
            torch.Tensor: Rotated tensor of the same shape.
        """
        # Randomly choose an angle
        p = random.uniform(0, 1)

        if p < 0.5:
            return frames
        else:
            p2 = random.uniform(0, 1)
            if p2 < 0.5:
                angle = 90
            else:
                angle = -90
        
        # Add channel dimension for each frame
        frames = frames.unsqueeze(1)  # Shape becomes [N, 1, H, W]
        
        # Rotate all frames at once
        rotated_frames = TF.rotate(frames, angle)
        
        # Remove channel dimension
        return rotated_frames.squeeze(1)

class TensorRandomShift:
    """Randomly shifts the tensor (image) within a specified range."""
    def __init__(self, shift_range=(0.1, 0.1)):
        """
        Args:
            shift_range (tuple): A tuple (shift_x, shift_y) specifying the range for shifting.
        """
        assert len(shift_range) == 2, "shift_range must be a tuple with (shift_x, shift_y)."
        self.shift_range = shift_range

    def __call__(self, frames):
        """
        Args:
            frames (torch.Tensor): Tensor of shape (batch_size, height, width).
        
        Returns:
            torch.Tensor: Shifted tensor of the same shape.
        """
        batch_size, height, width = frames.shape
        
        # Randomly choose shift values
        shift_x = random.uniform(-self.shift_range[0], self.shift_range[0])
        shift_y = random.uniform(-self.shift_range[1], self.shift_range[1])

        # Add channel dimension
        frames = frames.unsqueeze(1).float()

        # Create the affine transformation matrix
        theta = torch.tensor([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=torch.float)
        theta = theta.unsqueeze(0).repeat(batch_size, 1, 1)

        # Create the grid
        grid = F.affine_grid(theta, frames.size(), align_corners=False)

        # Apply the grid to the frames
        shifted_frames = F.grid_sample(frames, grid, align_corners=False)

        # Remove channel dimension
        return shifted_frames.squeeze(1)