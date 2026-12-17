import torch


def replace_linear_with_duallora(model, patterns, rank, alpha1, alpha2, use_fp8=False):
    """Install the same FP8 and DualLoRA wrappers used by ODTSR training."""
    def to_fp8(tensor):
        return tensor.to(dtype=torch.float8_e4m3fn) if use_fp8 else tensor

    for parameter in model.parameters():
        parameter.requires_grad = False

    def replace(parent, name_prefix=""):
        for name, module in list(parent.named_children()):
            full_name = f"{name_prefix}{name}"
            if isinstance(module, torch.nn.Linear):
                module.weight.data = to_fp8(module.weight.data)
                if module.bias is not None:
                    module.bias.data = to_fp8(module.bias.data)
                if any(pattern in full_name for pattern in patterns):
                    wrapped = DualLoRALinear(module, rank, alpha1, alpha2)
                    print(f"[lora] {full_name} -> DualLoRALinear")
                else:
                    wrapped = LinearFP8Wrapper(module)
                    print(f"[cast] {full_name} -> LinearFP8Wrapper (fp8={use_fp8})")
                setattr(parent, name, wrapped)
            else:
                replace(module, name_prefix=full_name + ".")

    replace(model)


class LinearFP8Wrapper(torch.nn.Module):
    """Cast a stored FP8 linear weight to the activation dtype for compute."""
    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def forward(self, x):
        weight = self.weight.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, weight, bias)


class DualLoRALinear(torch.nn.Module):
    """Apply separate LoRA adapters to the two halves of the image sequence."""
    def __init__(self, linear, rank, alpha1, alpha2):
        super().__init__()
        self.rank = rank
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.linear = linear

        device = linear.weight.device
        dtype = torch.bfloat16
        self.lora_A1 = torch.nn.Linear(linear.in_features, rank, bias=False).to(device=device, dtype=dtype)
        self.lora_B1 = torch.nn.Linear(rank, linear.out_features, bias=False).to(device=device, dtype=dtype)
        self.lora_A2 = torch.nn.Linear(linear.in_features, rank, bias=False).to(device=device, dtype=dtype)
        self.lora_B2 = torch.nn.Linear(rank, linear.out_features, bias=False).to(device=device, dtype=dtype)
        self.scaling1 = alpha1 / max(1, rank)
        self.scaling2 = alpha2 / max(1, rank)

        torch.nn.init.normal_(self.lora_A1.weight, std=1.0 / rank)
        torch.nn.init.zeros_(self.lora_B1.weight)
        torch.nn.init.normal_(self.lora_A2.weight, std=1.0 / rank)
        torch.nn.init.zeros_(self.lora_B2.weight)

    def _base_linear(self, x):
        weight = self.linear.weight.detach().to(dtype=x.dtype)
        bias = None if self.linear.bias is None else self.linear.bias.detach().to(dtype=x.dtype)
        return torch.nn.functional.linear(x, weight, bias)

    def forward(self, x):
        if x.ndim == 2:
            output = self._base_linear(x)
            delta1 = self.lora_B1(self.lora_A1(x)) * self.scaling1
            delta2 = self.lora_B2(self.lora_A2(x)) * self.scaling2
            return torch.stack([output + delta1, output + delta2], dim=1)

        _, doubled_length, _ = x.shape
        assert doubled_length % 2 == 0, "sequence length must be even"
        length = doubled_length // 2
        output = self._base_linear(x)
        output[:, :length] += self.lora_B1(self.lora_A1(x[:, :length])) * self.scaling1
        output[:, length:] += self.lora_B2(self.lora_A2(x[:, length:])) * self.scaling2
        return output
