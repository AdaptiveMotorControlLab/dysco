from abc import abstractmethod

import torch

from dysco.utils.registry import register_scheduler


class Scheduler(object):
    """
    A simple scheduler class to manage training parameters.
    """

    def __init__(self, init_value: float | tuple | torch.Tensor):
        self.current_epoch = 0
        self.init_val = torch.tensor(init_value)
        self.curr_val = torch.tensor(init_value)

    @abstractmethod
    def step(self) -> float | torch.Tensor:
        """
        Update the scheduler state for the next epoch.
        """
        self.current_epoch += 1
        return self.curr_val

    def __mul__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Multiply the current value by a scalar.
        """
        return self.curr_val * other

    def __truediv__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Divide the current value by a scalar.
        """
        return self.curr_val / other

    def __add__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Add a scalar to the current value.
        """
        return self.curr_val + other

    def __sub__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Subtract a scalar from the current value.
        """
        return self.curr_val - other

    def __radd__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Add a scalar to the current value (reverse operation).
        """
        return self.curr_val + other

    def __rsub__(self, other: float | torch.Tensor) -> torch.Tensor:
        """
        Subtract the current value from a scalar (reverse operation).
        """
        return other - self.curr_val

    def __gt__(self, other: float) -> bool:
        """
        Check if the current value is greater than a scalar.
        """
        return self.curr_val > other

    def __lt__(self, other: float) -> bool:
        """
        Check if the current value is less than a scalar.
        """
        return self.curr_val < other

    def __ge__(self, other: float) -> bool:
        """
        Check if the current value is greater than or equal to a scalar.
        """
        return self.curr_val >= other

    def __le__(self, other: float) -> bool:
        """
        Check if the current value is less than or equal to a scalar.
        """
        return self.curr_val <= other

    def __eq__(self, other: float) -> bool:
        """
        Check if the current value is equal to a scalar.
        """
        return self.curr_val == other

    def __bool__(self) -> bool:
        """
        Check if the scheduler is active (i.e., not a null scheduler).
        """
        return True


@register_scheduler("none")
class NullScheduler(Scheduler):
    """
    A null scheduler that does not change the value.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(1.0)

    def __bool__(self):
        return False

    def step(self) -> float:
        """
        Returns the initial value without changing it.
        """
        return self.init_val


@register_scheduler("const")
class ConstantScheduler(Scheduler):
    """
    A constant scheduler that keeps the value constant.
    """

    def __init__(self, init_value: float, **kwargs):
        super().__init__(init_value)

    def step(self) -> float:
        """
        Returns the current value without changing it.
        """
        return super().step()


@register_scheduler("linear")
class LinearScheduler(Scheduler):
    """
    A linear scheduler that updates the learning rate linearly.
    """

    def __init__(
        self,
        init_value: float,
        final_value: float,
        init_epoch: int,
        final_epoch: int,
        **kwargs,
    ):
        super().__init__(init_value)
        assert (
            final_epoch > init_epoch
        ), "Final epoch must be greater than initial epoch."

        self.final_val = final_value
        self.init_epoch = init_epoch
        self.final_epoch = final_epoch

    def step(self):
        if self.current_epoch < self.init_epoch:
            self.curr_val = self.init_val
        elif self.current_epoch > self.final_epoch:
            self.curr_val = self.final_val
        else:
            # Linear interpolation between init_val and final_val
            assert (
                self.final_epoch > self.init_epoch
            ), "Final epoch must be greater than initial epoch."
            self.curr_val = self.init_val + (self.final_val - self.init_val) * (
                (self.current_epoch - self.init_epoch)
                / (self.final_epoch - self.init_epoch)
            )
        return super().step()


@register_scheduler("log-linear")
class LogLinearScheduler(Scheduler):
    """
    A logarithmic linear scheduler that updates the learning rate logarithmically.
    """

    def __init__(
        self, init_value: float, final_value: float, final_epoch: int, **kwargs
    ):
        super().__init__(init_value)

        self.final_val = final_value
        self.final_epoch = final_epoch

    def step(self):
        if self.current_epoch == 0:
            self.curr_val = self.init_val
        else:
            self.curr_val = self.init_val * (self.final_val / self.init_val) ** (
                min(self.current_epoch, self.final_epoch) / self.final_epoch
            )
        return super().step()


@register_scheduler("on-off")
class OnOffScheduler(Scheduler):
    """
    A scheduler that toggles the value between two states at a given stage.
    """

    def __init__(
        self, init_value: float, final_value: float, init_epoch: int, **kwargs
    ):
        super().__init__(init_value)
        assert init_epoch > 0, "Toggle epoch must be greater than 0."
        self.final_value = final_value
        self.toggle_epoch = init_epoch

    def step(self) -> float:
        if self.current_epoch > self.toggle_epoch:
            self.curr_val = self.final_value
        return super().step()


@register_scheduler("on-off-linear")
class OnOffLinearScheduler(Scheduler):
    """
    A scheduler that toggles the value between two states at a given stage, with linear interpolation.
    """

    def __init__(
        self,
        init_value: float,
        final_value: float,
        init_epoch: int,
        final_epoch: int,
        **kwargs,
    ):
        super().__init__(init_value)
        assert (
            final_epoch > init_epoch
        ), "Final epoch must be greater than toggle epoch."

        self.final_value = final_value
        self.final_epoch = final_epoch
        self.toggle_epoch = init_epoch

    def step(self) -> float:
        if self.current_epoch > self.toggle_epoch:
            epoch = self.final_epoch - self.toggle_epoch
            self.curr_val = self.init_val + (self.final_value - self.init_val) * (
                min(self.current_epoch - self.toggle_epoch, epoch) / (epoch)
            )
        return super().step()


@register_scheduler("on-off-log-linear")
class OnOffLogLinearScheduler(Scheduler):
    """
    A scheduler that toggles the value between two states at a given stage, with logarithmic interpolation.
    """

    def __init__(
        self,
        init_value: float,
        toggle_value: float,
        final_value: float,
        init_epoch: int,
        final_epoch: int,
        **kwargs,
    ):
        super().__init__(init_value)
        assert (
            final_epoch > init_epoch
        ), "Final epoch must be greater than toggle epoch."

        self.final_value = final_value
        self.final_epoch = final_epoch
        self.toggle_value = toggle_value
        self.toggle_epoch = init_epoch

    def step(self) -> float:
        if self.current_epoch > self.toggle_epoch:
            epoch = self.final_epoch - self.toggle_epoch
            self.curr_val = self.toggle_value * (
                self.final_value / self.toggle_value
            ) ** (min(self.current_epoch - self.toggle_epoch, epoch) / (epoch))
        return super().step()


@register_scheduler("on-off-cycle")
class OnOffCycleScheduler(Scheduler):
    """
    A scheduler that toggles the value between two states cyclically.
    """

    def __init__(
        self, init_value: float, final_value: float, cycle_length: int, **kwargs
    ):
        super().__init__(init_value)
        assert cycle_length > 0, "Cycle length must be greater than 0."
        self.final_value = final_value
        self.cycle_length = cycle_length

    def step(self) -> float:
        if (self.current_epoch // self.cycle_length) % 2 == 1:
            self.curr_val = self.final_value
        else:
            self.curr_val = self.init_val
        return super().step()


@register_scheduler("exp")
class ExponentialScheduler(Scheduler):
    """
    An exponential scheduler that updates the value exponentially.
    """

    def __init__(self, init_value: float, final_value: float, gamma: float, **kwargs):
        super().__init__(init_value)
        self.final_val = final_value
        self.gamma = gamma

    def step(self) -> float | torch.Tensor:
        """
        Update the current value using an exponential rule.

        The value is multiplied by ``gamma`` every epoch::

            v_t = init_value * gamma ** t

        Once the value crosses ``final_value`` (i.e., overshoots in the direction
        of the exponential change), it is clipped to ``final_value`` and kept
        constant thereafter.

        Returns
        -------
        float | torch.Tensor
            The updated parameter value for this epoch.
        """
        # Exponential progression from the initial value
        self.curr_val = self.init_val * (self.gamma**self.current_epoch)

        # Clip to the user‑specified bound once reached
        if (self.final_val >= self.init_val and self.curr_val > self.final_val) or (
            self.final_val <= self.init_val and self.curr_val < self.final_val
        ):
            self.curr_val = torch.tensor(self.final_val)

        # Advance the internal epoch counter and return
        return super().step()


@register_scheduler("on-off-exp")
class OnOffExponentialScheduler(Scheduler):
    """
    An exponential scheduler that toggles the value between two states at a given stage.
    """

    def __init__(
        self,
        init_value: float,
        final_value: float,
        init_epoch: int,
        gamma: float,
        **kwargs,
    ):
        super().__init__(init_value)
        assert init_epoch > 0, "Toggle epoch must be greater than 0."
        self.final_value = final_value
        self.toggle_epoch = init_epoch
        self.curr_val = final_value
        self.gamma = gamma

    def step(self) -> float:
        if self.current_epoch > self.toggle_epoch:
            self.curr_val = self.init_val * (
                self.gamma ** (self.current_epoch - self.toggle_epoch)
            )
            if (
                self.final_value >= self.init_val and self.curr_val > self.final_value
            ) or (
                self.final_value <= self.init_val and self.curr_val < self.final_value
            ):
                self.curr_val = torch.tensor(self.final_value)
        return super().step()
