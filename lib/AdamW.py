# Modernized: Use PyTorch's built-in AdamW instead of custom implementation
# The custom AdamW used deprecated add_/addcmul_/addcdiv_ signatures
# that are incompatible with PyTorch 2.x
from torch.optim import AdamW