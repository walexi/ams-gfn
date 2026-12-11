"""TargetScaler module for handling target scaling in circuit graph datasets."""

import torch

from ams_gfn.data.constants import PEX_LOG10_FLOOR


class TargetScaler:
    """Class for scaling target values in circuit graph datasets."""

    def __init__(self):
        """Initialize the TargetScaler."""
        self.mean = None
        self.std = None

    def fit(self, data: torch.Tensor) -> "TargetScaler":
        """Fit the scaler to the given data.

        Args:
            data: The data to fit the scaler to.

        Returns:
            self
        """
        if not isinstance(data, torch.Tensor):
            raise TypeError("Data must be a torch.Tensor.")
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError("Data must be of shape (bs, 3).")

        self.mean = torch.mean(data, dim=0, keepdim=True)
        self.std = torch.std(data, dim=0, keepdim=True).clamp(PEX_LOG10_FLOOR)

        return self

    def scale(self, data: torch.Tensor) -> torch.Tensor:
        """Scale the given data using the stored mean and standard deviation.

        Args:
            data: The data to be scaled.

        Returns:
            The scaled data on the same device as the input data.
        """
        if not isinstance(data, torch.Tensor):
            raise TypeError("Data must be a torch.Tensor.")
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError("Data must be of shape (bs, 3).")

        data = torch.as_tensor(data)
        if self.mean is None or self.std is None:
            raise RuntimeError("The scaler must be fitted before scaling data.")

        data_scaled = (data - self.mean.to(data.device)) / self.std.to(data.device)
        return data_scaled

    def unscale(self, data_scaled: torch.Tensor) -> torch.Tensor:
        """Unscale the given data using the stored mean and standard deviation.

        Args:
            data_scaled: The scaled data to be unscaled.

        Returns:
            The unscaled data on the same device as the input scaled data.
        """
        if not isinstance(data_scaled, torch.Tensor):
            raise TypeError("Data must be a torch.Tensor.")
        if data_scaled.ndim != 2 or data_scaled.shape[1] != 3:
            raise ValueError("Data must be of shape (bs, 3).")

        if self.mean is None or self.std is None:
            raise RuntimeError("The scaler must be fitted before unscaling data.")

        data = data_scaled * self.std.to(data_scaled.device) + self.mean.to(
            data_scaled.device
        )
        return data

    def state_dict(self):
        """Return the state dictionary containing the mean and standard deviation.

        Returns:
            A dictionary containing the mean and standard deviation.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("The scaler has not been fitted yet.")

        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, state_dict):
        """Load the state dictionary containing the mean and standard deviation.

        Args:
            state_dict: The state dictionary containing the mean and standard deviation.

        """
        if "mean" not in state_dict or "std" not in state_dict:
            raise ValueError("State dictionary must contain 'mean' and 'std'.")

        self.mean = state_dict["mean"]
        self.std = state_dict["std"]
