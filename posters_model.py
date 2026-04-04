# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
posters_model.py — MobileNet V3 Small feature extractor for movie poster embeddings.

Loads a locally cached MobileNet V3 Small checkpoint (avoiding SSL issues with
torch.hub) and strips the classification head so the model outputs a 576-dim
embedding vector per poster image.

The weights file is expected at ``./models/mobilenet.pth``.  To obtain it::

    import torchvision.models as models
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    torch.save(m.state_dict(), "./models/mobilenet.pth")
"""

import torch
import torchvision.models as models

model_path = "./models/mobilenet.pth"

# Load architecture and inject cached weights (no network required at runtime)
mobilenet = models.mobilenet_v3_small()
mobilenet.load_state_dict(torch.load(model_path, map_location="cpu"))

# Strip the classifier head; output shape: (batch, 576)
model = torch.nn.Sequential(mobilenet.features, mobilenet.avgpool, torch.nn.Flatten())
model.eval()